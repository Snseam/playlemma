"""Lock trained policies and measure paired net scores over deals and retraining."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np

from . import arena, train
from .design import BONUSES, HERE, MODES, PAIRS, PRIMARY, TEST, base, digest, exclusions, read, save

LOCK = HERE / "lock.json"
RESULT = HERE / "results.json"


def plan():
    train.load()
    return {p.name: digest(p) for p in (train.LOCK, train.FILE, HERE / "trial.py", HERE / "audit.py")}


def verify():
    if json.loads(LOCK.read_bytes()) != plan():
        raise ValueError("Evaluation inputs changed")


@lru_cache(maxsize=1)
def simulator():
    return arena.Arena.duels(train.weights(), MODES)


def play(keys):
    engine = simulator()
    kept, rows = [], []
    for seed in keys:
        delta = engine.paired(arena.deal(seed))
        if delta is not None:
            kept.append(seed)
            rows.append(delta)
    shape = (len(rows), *engine.shape[:-1], len(arena.FEATURES))
    return np.asarray(kept, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)


def crossed(data, n, alpha, draws, seed):
    """Resample sparse deal x group totals. Missing rows have exactly zero score."""
    groups = data.shape[1]
    if n < len(data) or n < 1 or not groups:
        raise ValueError("Invalid paired matrix")
    cells, counts = np.unique(data[data.any(axis=1)], axis=0, return_counts=True)
    if counts.sum() < n:
        counts = np.append(counts, n - counts.sum())
        cells = np.vstack([cells, np.zeros((1, groups), dtype=data.dtype)])
    rng = np.random.default_rng(seed)
    reps = rng.multinomial(groups, np.full(groups, 1/groups), size=draws)
    scale = 2 * len(BONUSES) * groups * n
    values = np.empty(draws)
    for first in range(0, draws, 64):
        group = reps[first:first+64]
        deals = rng.multinomial(n, counts/n, size=len(group))
        values[first:first+len(group)] = ((deals @ cells) * group).sum(axis=1) / scale
    lo, hi = np.quantile(values, [alpha/2, 1-alpha/2])
    return dict(mean=float(data.sum()/scale), low=float(lo), high=float(hi), confidence=1-alpha)


def name(pair):
    return "_vs_".join(pair)


def compare(args):
    pair, rows, n, seeds, draws, rng = args
    net = rows[..., :3].sum(axis=-1)
    totals = net.sum(axis=1)
    wins = rows[..., 3].sum(axis=1)
    parts = rows[..., :3].sum(axis=(0, 1, 2))
    if parts.sum() != totals.sum() or np.any(abs(rows[..., 3]) > 1):
        raise ValueError("Invalid scores")
    scale = 2 * len(BONUSES) * len(seeds)
    alpha = .05 / len(PRIMARY) if pair in PRIMARY else .05
    return name(pair), dict(
        net=crossed(totals, n, alpha, draws, rng),
        win_delta=crossed(wins, n, alpha, draws, rng),
        positive_groups=int((totals.sum(axis=0) > 0).sum()),
        components={k: float(v / (scale*n)) for k, v in zip(arena.FEATURES[:3], parts, strict=True)},
        by_bonus={str(b): base.prior.interval(net[:, j].mean(axis=1)/2, n) for j, b in enumerate(BONUSES)},
        by_seed={str(s): float(totals[:, j].sum() / (2*n*len(BONUSES))) for j, s in enumerate(seeds)})


def evaluate(jobs):
    verify()
    config = read()
    seeds = config["sessions"]
    batches, samples = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for span in TEST:
            first, size = span
            exclude = exclusions(span)
            pieces = list(pool.map(play, arena.blocks(span, exclude)))
            keys, rows = (np.concatenate(items) for items in zip(*pieces))
            del pieces
            if (not np.all(np.diff(keys) > 0) or np.any(keys < first) or np.any(keys >= first+size)
                    or np.isin(keys, list(exclude)).any()):
                raise ValueError("Unexpected test deals")
            n = size-len(exclude)
            net = rows[..., :3].sum(axis=(0, 1, 3, 4)) / (n * len(seeds) * len(BONUSES) * 2)
            batches.append(dict(first=first, deals=n, stored=len(rows), trace=arena.trace(keys, rows),
                                net={name(p): float(v) for p, v in zip(PAIRS, net, strict=True)}))
            samples.append(rows)
            print("Holdout", first, n, "deals")
        count = sum(b["deals"] for b in batches)
        data = np.concatenate(samples)
        tasks = ((p, data[:, :, i], count, seeds, config["draws"], config["rng"])
                 for i, p in enumerate(PAIRS))
        results = dict(pool.map(compare, tasks))
    for p in PAIRS:
        total = sum(b["net"][name(p)] * b["deals"] for b in batches)
        if abs(total/count - results[name(p)]["net"]["mean"]) > 1e-12:
            raise ValueError("Incorrect pooling")
    passed = {m: all(results[name(p)]["net"]["low"] > 0 for p in PRIMARY if p[0] == m)
              for m in ("rule", "dynamic")}
    return dict(lock=digest(LOCK), deals=count, batches=batches, results=results, passed=passed)


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, plan())
        print("Frozen", digest(LOCK))
        return
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    report = evaluate(jobs)
    if mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Changed replay")
    print(mode, report["passed"], {name(p): report["results"][name(p)]["net"] for p in PRIMARY})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.mode, args.jobs)
