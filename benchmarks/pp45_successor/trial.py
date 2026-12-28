"""Frozen trial with crossed whole-deal and paired-retrain confidence bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import arena, train
from .design import (FAST, HERE, MARGIN, PAIRS, PART, PRIMARY, REFERENCES, RULES, SEEDS,
                     SPEC, TEST, digest, keys, prev, save)
from benchmarks.pp45_unseen.trial import name, trace

LOCK = HERE/"lock.json"
RESULT = HERE/"results.json"
ROWS = HERE/"paired.npz"


def plan():
    train.load()
    return {p.name: digest(p) for p in (SPEC, PART, train.NETWORK, train.FILE, HERE/"arena.py",
                                        HERE/"trial.py", HERE/"profile.py")}


def verify():
    if plan() != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed inputs")


def crossed(x, n, draws=prev.DRAWS):
    """Zeros stand for the omitted non-divergent trajectories, never dropped deals."""
    groups = x.shape[1]
    if n < len(x) or not n or not groups:
        raise ValueError("Wrong dimensions")
    cells, count = np.unique(x[x.any(axis=1)], axis=0, return_counts=True)
    if count.sum() < n:
        cells = np.vstack((cells, np.zeros(groups, dtype=x.dtype)))
        count = np.append(count, n-count.sum())
    rng = np.random.default_rng(prev.RNG)
    repeats = rng.multinomial(groups, np.full(groups, 1/groups), size=draws)
    values = np.empty(draws)
    for i in range(0, draws, 128):
        g = repeats[i:i+128]
        multiplicity = rng.multinomial(n, count/n, size=len(g))
        values[i:i+len(g)] = ((multiplicity @ cells)*g).sum(axis=1)/(2*n*groups)
    gate, low, primary, high = np.quantile(values, [.05/len(FAST), .025, .05, .975])
    return dict(mean=float(x.sum()/(2*n*groups)), low=float(low), high=float(high),
                lower95=float(primary), lower_gate=float(gate))


def compare(args):
    rule, pair, data, n = args
    net = data[..., :3].sum(axis=-1)
    wins = data[..., 3]
    if np.any(abs(wins) > 1):
        raise ValueError("Invalid win counts")
    parts = data[..., :3].sum(axis=(0, 1))/(2*n*len(SEEDS))
    row = dict(net=crossed(net, n), win=crossed(wins, n),
               components=dict(zip(arena.FIELDS[:3], parts.tolist(), strict=True)),
               by_seed=(net.sum(axis=0)/(2*n)).tolist())
    if not np.isclose(sum(row["components"].values()), row["net"]["mean"]):
        raise ValueError("Settlement error")
    return rule.key, name(pair), row


def gates(results):
    def improved(rule):
        row = results[rule.key][name(PRIMARY)]
        bound = row["net"]["lower95"]
        gain = bound > 0 if rule in prev.RULES[1:3] else bound >= -MARGIN["net"]
        return bool(gain and row["win"]["lower95"] >= -MARGIN["win"])

    def meets(rule, candidate):
        return all(results[rule.key][name((candidate, ref))][m]["lower_gate"] >= -tol
                   for ref in REFERENCES for m, tol in MARGIN.items())

    primary = {r.key: improved(r) for r in RULES}
    reference = {c: {r.key: meets(r, c) for r in RULES} for c in FAST}
    return dict(improved=all(primary.values()), by_rule=primary, reference=reference,
                earliest=next((c for c in FAST if all(reference[c].values())), None))


def batch_report(first, expected, ids, rows):
    if (len(ids) != len(rows) or not np.isin(ids, expected).all() or not np.all(np.diff(ids) > 0)
            or rows.shape[1:] != (*arena.SHAPE[:-1], len(arena.FIELDS))
            or not rows.any(axis=(1, 2, 3, 4)).all()):
        raise ValueError("Bad sparse archive")
    by_pair = rows[..., :3].sum(axis=(0, 3, 4))/(2*len(expected)*len(SEEDS))
    return dict(first=first, deals=len(expected), stored=len(rows), trace=trace(ids, rows),
                net={r.key: dict(zip(map(name, PAIRS), a.tolist(), strict=True))
                     for r, a in zip(RULES, by_pair, strict=True)})


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, plan())
        print("Locked", digest(LOCK))
        return
    verify()
    if mode == "test" and (RESULT.exists() or ROWS.exists()):
        raise FileExistsError("Use replay or check")
    start = perf_counter()
    batches, kept, samples = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for first, count in TEST:
            requested = keys(first)
            if len(requested) != count:
                raise ValueError("Incomplete split")
            if mode == "check":
                with np.load(ROWS) as saved:
                    mask = np.isin(saved["keys"], requested)
                    ids, rows = saved["keys"][mask], saved["rows"][mask]
            else:
                pieces = list(pool.map(arena.play, [requested[i:i+1024] for i in range(0, count, 1024)]))
                ids, rows = (np.concatenate(a) for a in zip(*pieces))
                del pieces
            batches.append(batch_report(first, requested, ids, rows))
            kept.append(ids)
            samples.append(rows)
            print("Deals", count, "nonzero", len(rows), round(perf_counter()-start, 2), "s", flush=True)
        ids, rows = np.concatenate(kept), np.concatenate(samples)
        if mode == "test":
            with ROWS.open("xb") as f:
                np.savez_compressed(f, keys=ids, rows=rows)
        else:
            with np.load(ROWS) as saved:
                np.testing.assert_array_equal(saved["keys"], ids)
                np.testing.assert_array_equal(saved["rows"], rows)
        n = sum(b["deals"] for b in batches)
        tasks = ((r, pair, rows[:, j, k], n) for j, r in enumerate(RULES) for k, pair in enumerate(PAIRS))
        results = {r.key: {} for r in RULES}
        for key, match, summary in pool.map(compare, tasks):
            avg = sum(b["net"][key][match]*b["deals"] for b in batches)/n
            if not np.isclose(summary["net"]["mean"], avg):
                raise ValueError("Pooled scores differ")
            results[key][match] = summary
    report = dict(lock=digest(LOCK), archive=digest(ROWS), batches=batches, deals=n,
                  results=results, gates=gates(results))
    elapsed = round(perf_counter()-start, 3)
    if mode == "test":
        save(RESULT, dict(**report, seconds=elapsed, jobs=jobs))
    elif report != train.old.stable(json.loads(RESULT.read_bytes())):
        raise ValueError("Changed outcomes")
    print(mode, elapsed, report["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check", "replay"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.mode, args.jobs)
