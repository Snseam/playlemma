"""Check both FPDou objectives against the pinned upstream observation and PyTorch layers."""
import ast
from collections import Counter
import copy
from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu import fpdou, perfect
from benchmarks.doudizhu.open_weights import checked
from projects.doudizhu.rules import deal


def reference():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Only the reviewed numeric methods are used. Input files have a pinned archive digest.
    env = dict(Counter=Counter, np=np, copy=copy, torch=torch, nn=torch.nn, F=torch.nn.functional,
               Card2Column={r: i for i, r in enumerate(perfect.VALUES)}, history_length=60,
               NumOnes2Array={i: np.array([1] * i + [0] * (4-i)) for i in range(5)},
               previous_position={role: perfect.ROLES[i-1] for i, role in enumerate(perfect.ROLES)})
    with ZipFile(BytesIO(checked("fpdou.zip"))) as z:
        for file, wanted in (('env/env.py', ['get_obs2d', '_cards2array2d_inplace']),
                             ('dmc/cnn_dist_models.py', ['BasicBlock', 'ResnetModel'])):
            module = ast.parse(z.read("fpdou/fpdou/" + file))
            module.body = [n for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                           and n.name in wanted]
            exec(compile(module, file, "exec"), env)
    models = {}
    for role in perfect.ROLES:
        model = env['ResnetModel'](69, 64, 64, 5)
        state = model.state_dict()
        for name, raw in zip(state, fpdou.arrays(role), strict=True):
            state[name] = torch.frombuffer(bytearray(raw.tobytes()), dtype=state[name].dtype).reshape(state[name].shape)
        model.load_state_dict(state, strict=True)
        models[role] = model.eval()
    cases = actions = 0
    error = 0.
    with torch.inference_mode():
        for seed in range(81000001, 81000005):
            g = deal(seed).step(3)
            while g.turn is not None:
                v = g.actor()
                obs = env["get_obs2d"](SimpleNamespace(**perfect.observation(v)))
                role, x = fpdou.inputs(v)
                np.testing.assert_array_equal(x, obs["x_batch"])
                t = torch.frombuffer(bytearray(x.tobytes()), dtype=torch.float32).reshape(x.shape)
                want = models[role]._forward_single_batch(t)[1]
                got = np.concatenate([fpdou.logits(role, x[j:j+32]) for j in range(0, len(x), 32)])
                err = float(np.max(np.abs(got - np.array(want.tolist()))))
                error = max(error, err)
                np.testing.assert_allclose(got, want.tolist(), rtol=1e-4, atol=1e-4)
                probs = torch.softmax(want, dim=1)
                score = int((probs * models[role].score).sum(1).argmax())
                win = int(probs[:, 4:].sum(1).argmax())
                if score != fpdou.choose(v, "score") or win != fpdou.choose(v, "winrate"):
                    raise ValueError("different greedy prediction")
                cases += 1
                actions += len(x)
                g = g.step(win)
    return dict(torch=torch.__version__, positions=cases, actions=actions, max_error=error, disagreements=0)


if __name__ == "__main__":
    print(json.dumps(reference(), indent=2))
