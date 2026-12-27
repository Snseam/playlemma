"""Optional external validation against separately released ONNX files. No deployment import."""
from collections import defaultdict
import json

import numpy as np

from benchmarks.doudizhu import douzero as dz
from benchmarks.doudizhu.weights import read_checked
from projects.doudizhu.rules import deal


def validate():
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {}
    checks = defaultdict(lambda: {"positions": 0, "values": 0, "disagreements": 0, "max_error": 0})
    for seed in range(480001, 480009):
        state = deal(seed).step(3)
        while state.turn is not None:
            view = state.actor()
            role, z, x = dz.observation(view)
            for group in ("WP", "ADP"):
                key = f"{group}-{role}"
                if key not in sessions:
                    sessions[key] = rt.InferenceSession(read_checked(key + ".onnx"), options,
                                                         providers=["CPUExecutionProvider"])
                expected = sessions[key].run(None, {"z": np.repeat(z[None], len(x), axis=0),
                                                    "x": x})[0].ravel()
                got = dz.forward(group, role, z, x)
                stats = checks[key]
                stats["positions"] += 1
                stats["values"] += len(x)
                stats["disagreements"] += int(got.argmax() != expected.argmax())
                stats["max_error"] = max(stats["max_error"], float(np.abs(got - expected).max()))
                np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-4)
            state = state.step(int(expected.argmax()))
    if any(x["disagreements"] for x in checks.values()):
        raise ValueError("ONNX and NumPy disagree on at least one decision")
    return {"runtime": rt.__version__, "numpy": np.__version__, "checks": checks}


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
