"""Freeze, play, or reproduce the two natural-deal batches and their uncertainty."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import arena, train
from .design import (DRAWS, FAST, HERE, MARGIN, PAIRS, REFERENCES, RNG, RULES, SEEDS,
                     SPEC, SPLIT, TEST, digest, save, seeds)

LOCK = HERE / "lock.json"
RESULT = HERE / "results.json"
ROWS = HERE / "paired.npz"


def plan():
    train.policy_data()
    return {p.name: digest(p) for p in (SPEC, SPLIT, train.AUX, train.FILE,
                                       HERE / "arena.py", HERE / "trial.py")}


def verify():
    if plan() != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed evaluation configuration")


def name(pair):
    return "_vs_".join(pair)


def crossed(data, n, draws=DRAWS):
    """Two-way bootstrap of paired seat sums. Sparse zeros retain their full mass."""
    groups = data.shape[1]
    if n < len(data) or n < 1 or groups == 0:
        raise ValueError("Invalid sample size")
    cells, counts = np.unique(data[data.any(axis=1)], axis=0, return_counts=True)
    if counts.sum() < n:
        counts = np.append(counts, n-counts.sum())
        cells = np.vstack((cells, np.zeros(groups, dtype=data.dtype)))
    rng = np.random.default_rng(RNG)
    reps = rng.multinomial(groups, np.full(groups, 1/groups), size=draws)
    scale = 2 * n * groups
    values = np.empty(draws)
    for i in range(0, draws, 128):
        g = reps[i:i+128]
        deals = rng.multinomial(n, counts/n, size=len(g))
        values[i:i+len(g)] = ((deals @ cells) * g).sum(axis=1)/scale
    gate, low, high = np.quantile(values, [.05/len(FAST), .025, .975])
    return dict(mean=float(data.sum()/scale), low=float(low), high=float(high),
                lower_gate=float(gate), nonzero_deals=int(data.any(axis=1).sum()))


def clears(summary):
    return all(summary[m]["lower_gate"] >= -tol for m, tol in MARGIN.items())


def compare(args):
    rule, pair, rows, n = args
    net = rows[..., :3].sum(axis=-1)
    wins = rows[..., 3]
    if np.any(abs(wins) > 1):
        raise ValueError("Win totals invalid")
    by_seed = net.sum(axis=0)/(2*n)
    parts = rows[..., :3].sum(axis=(0, 1))/(2*n*len(SEEDS))
    out = dict(net=crossed(net, n), win=crossed(wins, n), by_seed=by_seed.tolist(),
               components=dict(zip(arena.FIELDS[:3], parts.tolist(), strict=True)))
    if not np.isclose(parts.sum(), out["net"]["mean"]):
        raise ValueError("Settlement decomposition failed")
    if pair[0] in FAST and pair[1] in REFERENCES:
        out["passed"] = clears(out)
    return rule.key, name(pair), out


def trace(keys, rows):
    h = sha256(keys.astype("<i4").tobytes())
    h.update(rows.astype("<i2").tobytes())
    return h.hexdigest()


def inspect_batch(first, n, keys, rows):
    expected = np.array(list(seeds(first)))
    if (len(expected) != n or not np.all(np.diff(keys) > 0) or not np.isin(keys, expected).all()
            or rows.shape != (len(keys), *arena.SHAPE[:-1], len(arena.FIELDS))
            or not rows.any(axis=(1, 2, 3, 4)).all()):
        raise ValueError("Bad deal records")
    net = rows[..., :3].sum(axis=(0, 1, 3, 4))/(2*n*len(SEEDS)*len(RULES))
    return dict(first=first, deals=n, stored=len(rows), trace=trace(keys, rows),
                net={name(p): float(v) for p, v in zip(PAIRS, net, strict=True)})


def gates(results):
    return {m: all(results[r.key][name((m, ref))]["passed"] for r in RULES for ref in REFERENCES)
            for m in FAST}


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, plan())
        print("Locked", digest(LOCK))
        return
    verify()
    if mode == "test" and (ROWS.exists() or RESULT.exists()):
        raise FileExistsError("Already evaluated")
    start = perf_counter()
    batches, samples, kept = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for first, n in TEST:
            keys = list(seeds(first))
            if mode == "check":
                with np.load(ROWS) as data:
                    in_batch = np.isin(data["keys"], keys)
                    ids, rows = data["keys"][in_batch], data["rows"][in_batch]
            else:
                chunks = [keys[k:k+1024] for k in range(0, len(keys), 1024)]
                pieces = list(pool.map(arena.play, chunks))
                ids, rows = (np.concatenate(a) for a in zip(*pieces))
                del pieces
            batches.append(inspect_batch(first, n, ids, rows))
            print(first, "paired", n, "stored", len(ids), "elapsed", round(perf_counter()-start, 1), flush=True)
            kept.append(ids)
            samples.append(rows)
        ids, rows = np.concatenate(kept), np.concatenate(samples)
        if mode == "test":
            with ROWS.open("xb") as f:
                np.savez_compressed(f, keys=ids, rows=rows)
        else:
            with np.load(ROWS) as data:
                np.testing.assert_array_equal(data["keys"], ids)
                np.testing.assert_array_equal(data["rows"], rows)
        total = sum(n for _, n in TEST)
        jobs_in = ((r, p, rows[:, j, k], total) for j, r in enumerate(RULES) for k, p in enumerate(PAIRS))
        results = {r.key: {} for r in RULES}
        for rkey, pair, row in pool.map(compare, jobs_in):
            results[rkey][pair] = row
    for pair in map(name, PAIRS):
        batch_mean = sum(b["deals"] * b["net"][pair] for b in batches) / total
        if not np.isclose(batch_mean, np.mean([v[pair]["net"]["mean"] for v in results.values()])):
            raise ValueError("Rule and batch totals disagree")
    passed = gates(results)
    report = dict(lock=digest(LOCK), archive=digest(ROWS), deals=total, batches=batches,
                  results=results, passed=passed, earliest=next((m for m in FAST if passed[m]), None))
    if mode == "test":
        save(RESULT, dict(**report, jobs=jobs, seconds=round(perf_counter()-start, 3)))
    elif report != train.stable(json.loads(RESULT.read_bytes())):
        raise ValueError("Replay mismatch")
    print(mode, passed, round(perf_counter()-start, 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check", "replay"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.mode, args.jobs)
