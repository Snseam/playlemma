"""Refit new policies with the frozen selector and identical self-play budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from research.pp45 import learned_kl as learner
from . import examples, fit
from .design import BONUSES, GRID, HERE, MODES, SPEC, base, digest, read, save

LOCK = HERE / "training_lock.json"
FILE = HERE / "policies.json"


def plan():
    fit.read()
    return {p.name: digest(p) for p in (SPEC, fit.MODEL, HERE / "train.py")}


@lru_cache(maxsize=1)
def selector():
    return fit.read()["model"]


def select(mode, b, stage, features):
    if mode == "fixed":
        return None
    if mode == "standard":
        return base.TARGETS[b]
    scores = learner.predict(selector(), mode, BONUSES.index(b), stage, features)
    return GRID[int(np.argmax(scores))]


def group(task):
    b, seed = task
    head = base.load()["hyper"].bind(b)
    weights = {m: np.zeros(base.WIDTH) for m in MODES}
    logs = {m: [] for m in MODES}
    trace = sha256()
    for i, deals, settings in examples.batches(seed):
        trace.update(np.array([s for s, _ in deals], dtype="<i4").tobytes())
        # Share samples only when both the starting hands and the entire
        # incoming policy coincide. Each mode keeps its own subsequent path.
        samples, fits = {}, {}
        for m in MODES:
            w = weights[m]
            key = w.tobytes()
            if key not in samples:
                samples[key] = base.collect(deals, b, head, w)
            batch, info = samples[key]
            if m in ("fixed", "dynamic") and (key, None) not in fits:
                fits[key, None] = base.target_kl.adjust(w, batch, target=None, **settings)
            features = learner.context(batch, w, fits[key, None]) if m == "dynamic" else None
            target = select(m, b, i, features)
            if (key, target) not in fits:
                fits[key, target] = base.target_kl.adjust(w, batch, target=target, **settings)
            chosen = fits[key, target]
            weights[m] = chosen.weights
            row = dict(**info, target=target, kl=chosen.kl, beta=chosen.beta, attempts=len(chosen.trials))
            if features is not None:
                row["features"] = features.tolist()
            logs[m].append(row)
    return dict(bonus=b, seed=seed, deals=trace.hexdigest(), batches=logs,
                weights={m: w.tolist() for m, w in weights.items()})


def tasks():
    return [(b, seed) for seed in read()["sessions"] for b in BONUSES]


def validate(groups):
    if [(g["bonus"], g["seed"]) for g in groups] != tasks():
        raise ValueError("Unpaired training groups")
    for seed in read()["sessions"]:
        if len({g["deals"] for g in groups if g["seed"] == seed}) != 1:
            raise ValueError("Unpaired starting hands")
    for g in groups:
        if len({g["batches"][m][0]["data"] for m in MODES}) != 1:
            raise ValueError("Different first batches")
        for m in MODES:
            if len(g["batches"][m]) != base.ROUNDS:
                raise ValueError("Missing batch")
            for i, row in enumerate(g["batches"][m]):
                if row["target"] != select(m, g["bonus"], i, row.get("features")):
                    raise ValueError("Selector output changed")


def load():
    data = json.loads(FILE.read_bytes())
    if data["training"] != digest(LOCK) or json.loads(LOCK.read_bytes()) != plan():
        raise ValueError("Changed training inputs")
    validate(data["groups"])
    return data["groups"]


def weights():
    groups = {(g["bonus"], g["seed"]): g["weights"] for g in load()}
    seeds = read()["sessions"]
    return np.asarray([[[groups[b, s][m] for s in seeds] for m in MODES] for b in BONUSES])


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, plan())
        print("Frozen", digest(LOCK))
        return
    if json.loads(LOCK.read_bytes()) != plan():
        raise ValueError("Unverified selector")
    if mode == "train" and FILE.exists():
        raise FileExistsError(FILE)
    start = perf_counter()
    groups = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for item in pool.map(group, tasks()):
            groups.append(item)
            if len(groups) % 12 == 0:
                print(len(groups), "groups", round(perf_counter()-start, 2), "s")
    validate(groups)
    if mode == "train":
        save(FILE, dict(training=digest(LOCK), groups=groups, jobs=jobs, seconds=perf_counter()-start))
    elif load() != groups:
        raise ValueError("Training replay differs")
    print(mode, len(groups) * len(MODES), "policies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "train", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.mode, args.jobs)
