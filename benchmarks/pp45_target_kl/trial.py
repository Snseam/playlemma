"""Freeze exact policies and scoring, then play the two predeclared holdouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from .arena import FEATURES, chunk
from .train import (BONUSES, FILE, HERE, HOLDOUTS, PAIRS, PRIMARY, SEEDS, SPEC,
                    digest, prior, read, save)

LOCK = HERE / "lock.json"
RESULT = HERE / "results.json"
SCALE = 2 * len(BONUSES) * len(SEEDS)


def lock():
    read()
    if len(SEEDS) != prior.R or SCALE != prior.SCALE:
        raise ValueError("Incompatible crossed bootstrap")
    return {p.name: digest(p) for p in
            (SPEC, FILE, HERE / "arena.py", HERE / "trial.py", HERE / "audit.py")}


def verify():
    if json.loads(LOCK.read_bytes()) != lock():
        raise ValueError("Changed policy or evaluation code")


def name(pair):
    return "_vs_".join(pair)


def summarize(values, count, pooled=False):
    report = {}
    for i, pair in enumerate(PAIRS):
        rows = values[:, :, i]
        net = rows[..., :3].sum(axis=-1)
        totals = net.sum(axis=1)
        wins = rows[..., 3].sum(axis=1)
        parts = rows[..., :3].sum(axis=(0, 1, 2))
        if parts.sum() != totals.sum() or np.any(abs(rows[..., 3]) > 1):
            raise ValueError("Invalid settlement")
        record = dict(net=prior.interval(totals.sum(axis=1) / SCALE, count),
                      win_delta=prior.interval(wins.sum(axis=1) / SCALE, count),
                      positive_groups=int((totals.sum(axis=0) > 0).sum()),
                      components={k: prior.rounded(v / (count * SCALE))
                                  for k, v in zip(FEATURES[:3], parts, strict=True)})
        if pooled:
            record["by_bonus"] = {str(b): prior.interval(net[:, j].mean(axis=1) / 2, count)
                                  for j, b in enumerate(BONUSES)}
            record["by_seed"] = {str(s): prior.interval(totals[:, j] / (2 * len(BONUSES)), count)
                                 for j, s in enumerate(SEEDS)}
            if pair in PRIMARY or "target" in pair:
                record["joint_net"] = prior.crossed(totals, count)
            if pair in PRIMARY:
                record["joint_win_delta"] = prior.crossed(wins, count)
        report[name(pair)] = record
    return dict(deals=count, stored=len(values), matches=report)


def evaluate(jobs):
    verify()
    blocks, batches = [], []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for first, n in HOLDOUTS:
            tasks = [(first + i, min(2048, n - i)) for i in range(0, n, 2048)]
            pieces = list(pool.map(chunk, tasks))
            keys, values = (np.concatenate(items) for items in zip(*pieces))
            del pieces
            if not np.all(np.diff(keys) > 0) or np.any(keys < first) or np.any(keys >= first + n):
                raise ValueError("Unexpected deals")
            trace = sha256(keys.tobytes())
            trace.update(values.tobytes())
            batches.append(dict(first=first, paired_sha256=trace.hexdigest(), **summarize(values, n)))
            blocks.append(values)
            print("Holdout", first, n, round(perf_counter() - start, 2), "s")
    pooled = summarize(np.concatenate(blocks), sum(n for _, n in HOLDOUTS), pooled=True)
    passed = all(pooled["matches"][name(p)]["joint_net"]["low"] > 0 for p in PRIMARY)
    return dict(lock=digest(LOCK), batches=batches, pooled=pooled, strength_passed=passed)


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, lock())
        print("Frozen", digest(LOCK))
        return
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    report = evaluate(jobs)
    if mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Holdout replay differs")
    print(mode, {name(p): report["pooled"]["matches"][name(p)]["joint_net"] for p in PRIMARY},
          report["strength_passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
