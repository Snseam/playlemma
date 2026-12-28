"""Create paired counterfactual updates at every stage, without using evaluation rewards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pp45 import learned_kl as learner
from .design import BONUSES, GRID, HERE, SPEC, base, digest, read, save

FILE = HERE / "examples.npz"
RECORD = HERE / "examples.json"


def plan():
    data = read()
    return dict(protocol=digest(SPEC), source=digest(HERE / "examples.py"),
                learner=digest(Path(learner.__file__)), seeds=data["teachers"],
                features=list(learner.FEATURES), order="bonus, seed, round, candidate")


def batches(seed):
    stream = base.selected(seed)
    for i in range(base.ROUNDS):
        deals = [(seed + n - 1, state) for n, state in islice(stream, base.DEALS)]
        if len(deals) != base.DEALS:
            raise ValueError("Insufficient starting deals")
        yield i, deals, dict(rate=base.RATE / np.sqrt(i + 1), steps=base.STEPS)


def fit(task):
    b, j, seed = task
    head = base.load()["hyper"].bind(b)
    w = np.zeros(base.WIDTH)
    records = []
    for i, deals, settings in batches(seed):
        batch, info = base.collect(deals, b, head, w)
        probe = base.target_kl.adjust(w, batch, target=None, **settings)
        features = learner.context(batch, w, probe)
        options = [base.target_kl.adjust(w, batch, target=t, **settings) for t in GRID]
        carry = (j + i) % len(GRID)
        records.append(dict(features=features, weights=[o.weights for o in options],
                            kl=[o.kl for o in options], beta=[o.beta for o in options],
                            carry=carry, **info))
        w = options[carry].weights
    return records


def generate(jobs, seeds):
    tasks = [(b, j, s) for b in BONUSES for j, s in enumerate(seeds)]
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for results in pool.map(fit, tasks):
            rows.append(results)
            if len(rows) % len(seeds) == 0:
                print(len(rows), "trajectories", round(perf_counter() - start, 2), "s")
    arrays = {}
    for key in rows[0][0]:
        a = np.asarray([[r[key] for r in group] for group in rows])
        arrays[key] = a.reshape(len(BONUSES), len(seeds), *a.shape[1:])
    return arrays


def load():
    meta = json.loads(RECORD.read_bytes())
    if meta["plan"] != plan() or meta["archive"] != digest(FILE):
        raise ValueError("Training examples changed")
    with np.load(FILE, allow_pickle=False) as f:
        return dict(f)


def run(mode, jobs):
    config = plan()
    if mode == "train" and (FILE.exists() or RECORD.exists()):
        raise FileExistsError(FILE)
    start = perf_counter()
    arrays = generate(jobs, config["seeds"])
    if mode == "train":
        with FILE.open("xb") as f:
            np.savez_compressed(f, **arrays)
        save(RECORD, dict(plan=config, archive=digest(FILE), jobs=jobs, seconds=perf_counter()-start))
    else:
        expected = load()
        for key, a in arrays.items():
            np.testing.assert_array_equal(a, expected[key])
    print(mode, arrays["weights"].shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.mode, args.jobs)
