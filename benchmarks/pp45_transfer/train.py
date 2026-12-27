"""Train equal-size PP45 adapters or reproduce their saved weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pp45.transfer import Model, fit
from .data import PLAN, training_data

HERE = Path(__file__).resolve().parent
CONFIG = dict(seed=94717, width=32, epochs=32, batch=512, rate=.004)
MODELS = HERE / "models.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False,
                  **({"separators": (",", ":")} if "weights" in value else {"indent": 2}))
        f.write("\n")


def load(path=MODELS):
    saved = json.loads(path.read_bytes())
    if saved["plan"] != PLAN["train"] or saved["config"] != CONFIG:
        raise ValueError("Training plan changed")
    return {k: Model.load(k, v) for k, v in saved["weights"].items()}


def run(path, check):
    start = perf_counter()
    x, z, y, info = training_data()
    times = {"collect_s": round(perf_counter() - start, 3)}
    weights = {}
    for kind in ("hyper", "direct"):
        start = perf_counter()
        model = fit(kind, x, z, y, **CONFIG)
        times[kind + "_s"] = round(perf_counter() - start, 3)
        weights[kind] = model.export()
    print(info, times)
    if check:
        old = load(path)
        if json.loads(path.read_bytes())["data"] != info:
            raise ValueError("Training data changed")
        for kind, params in weights.items():
            for name, w in params.items():
                np.testing.assert_allclose(w, getattr(old[kind], name), atol=1e-8, rtol=1e-8)
        print("Training reproduced")
    else:
        save(path, dict(config=CONFIG, plan=PLAN["train"], data=info, times=times, weights=weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODELS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.output, args.check)
