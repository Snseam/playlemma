"""Optional one-off verification against CPU PyTorch primitives, without torch.load."""
import json
import numpy as np
from benchmarks.doudizhu import residual
from projects.doudizhu.rules import deal


def verify():
    import torch
    import torch.nn.functional as fn
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    params = {}
    for role in residual.ROLES:
        with residual.archive(role) as blob:
            params[role] = [torch.frombuffer(bytearray(blob.read(f"archive/data/{i}")),
                                             dtype=torch.float32) for i in range(104)]

    def reference(role, z, meta):
        data = params[role]

        def conv(x, idx, stride=1, size=3):
            kernel = data[idx].reshape(-1, x.size(1), size)
            out = fn.conv1d(x, kernel, stride=stride, padding=size // 2)
            return fn.batch_norm(out, data[idx + 3], data[idx + 4], data[idx + 1], data[idx + 2])

        x = fn.relu(conv(torch.tensor(z.tolist()), 0, 2))
        for n in (6, 36, 66):
            y = conv(fn.relu(conv(x, n, 2)), n + 6)
            x = fn.relu(y + conv(x, n + 12, 2, 1))
            x = fn.relu(x + conv(fn.relu(conv(x, n + 18)), n + 24))
        m = torch.tensor(meta.tolist()).repeat(x.shape[0], 4)
        x = torch.cat((m, x.flatten(1)), dim=1)
        for i in range(96, 104, 2):
            w = data[i].reshape(-1, x.size(1))
            x = fn.leaky_relu(fn.linear(x, w, data[i + 1]))
        return np.asarray(x.flatten().tolist())

    stats = {"torch": torch.__version__, "positions": 0, "values": 0, "max_error": 0}
    for seed in range(68000001, 68000005):
        g = deal(seed).step(3)
        while g.turn is not None:
            v = g.actor()
            obs = residual.observation(v, range(len(v.actions)))
            got, expected = residual.forward(*obs), reference(*obs)
            np.testing.assert_allclose(got, expected, atol=3e-5, rtol=1e-4)
            if got.argmax() != expected.argmax():
                raise ValueError("different residual decisions")
            stats["positions"] += 1
            stats["values"] += len(got)
            stats["max_error"] = max(stats["max_error"], float(np.abs(got - expected).max()))
            g = g.step(int(expected.argmax()))
    return stats


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
