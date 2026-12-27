"""Freeze before seeing holdouts. Estimate uncertainty in deals and retraining separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from benchmarks.pp45_adapt.trial import bootstrap, interval, rounded
from .arena import FEATURES, NAMES, R, chunk
from .train import BONUSES, FILE, HERE, SEEDS, WINDOW, digest, duel, read, save

PROBE = (1024000001, 16384)
SANITY = (1025000001, 8192)
TEST = ((1029000001, 262144), (1031000001, 262144))
SPEC = HERE / "protocol.json"
RESULT = HERE / "results.json"
PRIMARY = ("dynamic_vs_fixed", "dynamic_vs_shuffled")
DRAWS = 10000
RNG = 513019
SCALE = 2 * len(BONUSES) * R


def plan():
    read()
    spans = [(duel.FIRST, duel.COUNT), *((s, WINDOW) for s in SEEDS), PROBE, SANITY, *TEST]
    if any(s + n > b for (s, n), (b, _) in zip(spans, spans[1:])):
        raise ValueError("Overlapping deal ranges")
    files = (FILE, HERE / "arena.py", HERE / "trial.py", HERE / "probe.py",
             HERE.parent / "pp45_adapt/trial.py")
    return dict(files={str(f.relative_to(HERE.parent)): digest(f) for f in files},
                training_seeds=list(SEEDS), bonuses=list(BONUSES), pairs=list(NAMES),
                mechanics_probe=list(PROBE), implementation_checks=list(SANITY),
                holdouts=[list(s) for s in TEST], confirmations=list(PRIMARY),
                draws=DRAWS, rng=RNG,
                goal="Greedy direct duels at the same reward. Dynamic must exceed fixed and "
                     "shuffled in net, with both adjusted lower bounds > 0. No model selection.",
                method="Equal weight per seat, bonus, training run and deal. Independently "
                       "resample whole deals and matched training groups, preserving their cross. "
                       "Two-sided percentile 97.5% per comparison; Bonferroni 95% family.",
                diagnostic="Conditional whole-deal 95% intervals, two batches, bonus and seed "
                           "breakdowns, win change, components, reverse, reference, and probe.")


def crossed(values, count):
    """Independent row and column bootstrap on a sparse deal x training-group matrix.

    Each row holds one whole deal summed over its two seats and four bonuses.
    Identical vectors share a multinomial cell. Unchanged deals still have mass.
    """
    if values.ndim != 2 or values.shape[1] != R or len(values) > count:
        raise ValueError("Expected paired deal totals by training group")
    nonzero = values[np.any(values, axis=1)]
    cells, freq = np.unique(nonzero, axis=0, return_counts=True)
    if len(nonzero) < count:
        cells = np.vstack((cells, np.zeros((1, R), dtype=values.dtype)))
        freq = np.append(freq, count - len(nonzero))
    rng = np.random.default_rng(RNG)
    training = rng.multinomial(R, np.full(R, 1 / R), size=DRAWS)
    draws = np.empty(DRAWS)
    freq = freq / count
    for start in range(0, DRAWS, 64):
        sample = training[start:start + 64]
        deals = rng.multinomial(count, freq, size=len(sample))
        totals = deals @ cells
        draws[start:start + len(sample)] = (totals * sample).sum(axis=1) / (count * SCALE)
    low, high = np.quantile(draws, [.0125, .9875])
    return dict(mean=rounded(values.sum() / (count * SCALE)), low=rounded(low), high=rounded(high),
                distinct_deal_vectors=len(freq))


def summarize(data, n, confirm=False):
    # Retained rows: deal x reward x match x training run x (remaining, extra, bomb, wins).
    report = {}
    primary = {}
    for k, pair in enumerate(NAMES):
        rows = data[:, :, k]
        net = rows[..., :3].sum(axis=-1)
        per_seed = net.sum(axis=1)
        sums = per_seed.sum(axis=1)
        components = rows.sum(axis=(1, 2)) / SCALE
        if not np.array_equal(components[:, :3].sum(axis=1).round(10), (sums / SCALE).round(10)):
            raise ValueError("Net does not match components")
        record = dict(net=bootstrap(sums, n, SCALE), win_delta=interval(components[:, 3], n),
                      components={key: rounded(components[:, j].sum() / n)
                                  for j, key in enumerate(FEATURES[:3])},
                      positive_groups=int((per_seed.sum(axis=0) > 0).sum()),
                      by_bonus={str(b): interval(net[:, i].mean(axis=1) / 2, n)
                                for i, b in enumerate(BONUSES)},
                      by_seed={str(s): interval(per_seed[:, i] / (2 * len(BONUSES)), n)
                               for i, s in enumerate(SEEDS)})
        report[pair] = record
        if confirm and pair in PRIMARY:
            primary[pair] = crossed(per_seed, n)
    return dict(deals=n, stored=len(data), matches=report, primary=primary)


def evaluate(jobs):
    spec = plan()
    if json.loads(SPEC.read_bytes()) != spec:
        raise ValueError("Frozen inputs changed")
    blocks, records = [], []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for first, n in TEST:
            pieces = list(pool.map(chunk, ((first + i, min(2048, n - i)) for i in range(0, n, 2048))))
            keys, values = (np.concatenate(items) for items in zip(*pieces))
            del pieces
            if (not np.all(np.diff(keys) > 0) or np.any(keys < first) or np.any(keys >= first + n)):
                raise ValueError("Invalid replay seeds")
            trace = sha256(keys.astype("<i4").tobytes())
            trace.update(values.astype("<i2").tobytes())
            records.append(dict(first=first, paired_sha256=trace.hexdigest(), **summarize(values, n)))
            blocks.append(values)
            print("Holdout", first, n, round(perf_counter() - start, 2), "s")
    pooled = summarize(np.concatenate(blocks), sum(n for _, n in TEST), confirm=True)
    return dict(protocol=digest(SPEC), batches=records, pooled=pooled,
                passed=all(pooled["primary"][pair]["low"] > 0 for pair in PRIMARY))


def run(mode, jobs):
    if mode == "freeze":
        save(SPEC, plan())
        print("Frozen", digest(SPEC))
        return
    if mode == "test" and RESULT.exists():
        raise FileExistsError("Use check to reproduce")
    report = evaluate(jobs)
    if mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Duel results changed")
    print(mode, report["pooled"]["primary"], report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
