"""Frozen comparisons. All statistics use whole deals including unchanged games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from statistics import NormalDist

import numpy as np

from .arena import ARMS, OPPONENTS, chunk
from .train import (BONUSES, HERE, LOG, REPEATS, WINDOW, digest, save, trained)

DEV = (935000001, 16384)
TEST = (936000001, 131072)
PRIMARY = "tuned-1024"
CONTROLS = ("scratch-1024", "old-1024", "plain-1024", "direct-1024", "scratch-4096")
LOCK = HERE / "protocol.json"
RESULTS = HERE / "results.json"
BOOT = 10000
RNG = 250175


def protocol():
    trained()
    spans = [(first, WINDOW) for first in REPEATS] + [DEV, TEST]
    if any(a + n > b for (a, n), (b, _) in zip(spans, spans[1:])):
        raise ValueError("Overlapping deal splits")
    return dict(dev=list(DEV), test=list(TEST), bonuses=list(BONUSES), seeds=list(REPEATS),
                arms=list(ARMS), opponents=list(OPPONENTS),
                hashes={p.name: digest(p) for p in (LOG, HERE / "arena.py", HERE / "trial.py")},
                primary=PRIMARY, bootstrap=BOOT, random_seed=RNG,
                goal="Net > 0 vs zero in direct seat-swapped play, 95% paired percentile "
                     "bootstrap lower bound > 0. Same exact solver on both sides.",
                controls=list(CONTROLS),
                secondary="Tuned-1024 minus each control on the same two opponents, "
                          "Bonferroni 95% familywise paired normal intervals.",
                method="Equal weights across 4 bonuses, 3 training runs and both seats per deal. "
                       "V8 measures changes vs zero against V8, with the same exact solver. "
                       "Win rate, other budgets, single bonuses and single seeds descriptive.")


def rounded(num):
    return round(float(num), 8)


def interval(values, count, comparisons=1):
    # Missing rows are exactly zero, not missing observations.
    s = np.asarray(values, dtype=np.float64)
    mean = s.sum() / count
    variance = max(0., s @ s - count * mean ** 2) / (count - 1)
    width = NormalDist().inv_cdf(1 - .025 / comparisons) * np.sqrt(variance / count)
    return dict(mean=rounded(mean), low=rounded(mean - width), high=rounded(mean + width),
                nonzero=int(np.count_nonzero(s)))


def bootstrap(sums, count, scale):
    """Multinomial counts of distinct *deal totals* implement exact ordinary resampling."""
    values, freq = np.unique(np.append(sums, 0), return_counts=True)
    freq[values == 0] += count - len(sums) - 1
    rng = np.random.default_rng(RNG)
    draws = rng.multinomial(count, freq / count, size=BOOT) @ values
    limits = np.quantile(draws / (scale * count), [.025, .975])
    return dict(mean=rounded(sums.sum() / (scale * count)), low=rounded(limits[0]),
                high=rounded(limits[1]), nonzero=int(np.count_nonzero(sums)))


def summary(rows, count):
    # rows: deal, opponent, bonus, strategy, repeat, (net, win, trajectory).
    scale = 2 * len(BONUSES) * len(REPEATS)
    totals = rows.sum(axis=(2, 4))
    if np.any(totals[:, :, 0]):
        raise ValueError("Inconsistent reference")
    report = {}
    for j, name in enumerate(OPPONENTS):
        outcomes = {}
        for i, arm in enumerate(ARMS):
            s = totals[:, j, i] / scale
            outcomes[arm] = dict(net=interval(s[:, 0], count), win=interval(s[:, 1], count),
                                 changed=rounded(s[:, 2].sum() / count))
        report[name] = outcomes
    idx = ARMS.index(PRIMARY)
    main = bootstrap(totals[:, 0, idx, 0], count, scale)
    both = totals[..., 0].mean(axis=1) / scale
    comparisons = {k: interval(both[:, idx] - both[:, ARMS.index(k)], count, len(CONTROLS))
                   for k in CONTROLS}
    # Split breakdowns are descriptive and not used to choose the checkpoint.
    by_bonus = {}
    for j, b in enumerate(BONUSES):
        by_bonus[str(b)] = {
            k: interval(rows[:, 0, j, i, :, 0].mean(axis=1) / 2, count)
            for i, k in enumerate(ARMS)}
    by_seed = {str(s): interval(rows[:, 0, :, idx, j, 0].mean(axis=1) / 2, count)
               for j, s in enumerate(REPEATS)}
    return dict(deals=count, changed_deals=len(rows), primary=main, passed=main["low"] > 0,
                against=report, secondary=comparisons, duel_by_bonus=by_bonus, duel_by_seed=by_seed)


def evaluate(split, jobs):
    first, count = split
    tasks = [(first + i, min(2048, count - i)) for i in range(0, count, 2048)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        blocks = list(pool.map(chunk, tasks))
    indices, rows = (np.concatenate(items) for items in zip(*blocks))
    if not np.all(np.diff(indices) > 0):
        raise ValueError("Duplicate or unordered deals")
    trace = sha256(indices.astype("<i4").tobytes())
    trace.update(rows.astype("<i2").tobytes())
    return dict(paired_sha256=trace.hexdigest(), **summary(rows, count))


def run(command, jobs):
    spec = protocol()
    if command == "freeze":
        save(LOCK, spec)
        return
    if command == "dev":
        report = evaluate(DEV, jobs)
        print(json.dumps(report["against"]["zero"], indent=2))
        return
    if spec != json.loads(LOCK.read_bytes()):
        raise ValueError("Protocol changed")
    if command == "test" and RESULTS.exists():
        raise FileExistsError("Use check to reproduce the test")
    report = dict(protocol=digest(LOCK), **evaluate(TEST, jobs))
    if command == "test":
        save(RESULTS, report)
    elif report != json.loads(RESULTS.read_bytes()):
        raise ValueError("Frozen results changed")
    print("Primary", report["primary"], "passed", report["passed"])
    print("Secondary", report["secondary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
