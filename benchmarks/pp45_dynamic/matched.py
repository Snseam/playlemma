"""After the main study, rescale each residual to its paired fixed-policy KL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from research.pp45.anchored import WIDTH, log_policy, pack
from . import arena, probe, trial
from .train import BONUSES, HERE, MODES, SEEDS, digest, load, save

SPEC = HERE / "matched_protocol.json"
RESULT = HERE / "matched_results.json"
AUDIT = (1033000001, 8192)
HOLDOUT = (1035000001, 262144)
PAIRS = ("dynamic_vs_fixed", "reverse_vs_fixed")


def positions(bonus, model, split):
    player = probe.RulePlayer(bonus, model)
    first, n = split
    for seed in range(first, first + n):
        state = probe.deal(seed)
        if not any(map(probe.quad, state.hands)):
            continue
        while state.winner is None:
            view = probe.View.from_state(state)
            ids = probe.candidates(view)
            if len(ids) > 1 and not probe.situation(view):
                yield (*probe.encoding(view, player.adapter, ids), np.zeros(len(ids)))
            state = state.play(view.actions[player(view)])


def drift(ref, delta, scale):
    logs = log_policy(ref + scale * delta)
    return float((np.exp(logs) * (logs - ref)).sum(axis=-1).mean())


def match(ref, delta, target):
    # For nonnegative a, d KL(softmax(ref + a*d) || p_ref)/da = a Var_p(d).
    lo, hi = 0., 8.
    if not 0 <= target <= drift(ref, delta, hi):
        raise ValueError("Unreachable KL target")
    for _ in range(30):
        mid = (lo + hi) / 2
        if drift(ref, delta, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def measure(split, factors=None):
    model = load()["hyper"]
    weights = arena.Matches().weights[:, :-1].reshape(len(BONUSES), len(MODES), len(SEEDS), WIDTH)
    calibrating = factors is None
    if calibrating:
        factors = np.ones(weights.shape[:-1])
    if factors.shape != weights.shape[:-1] or not np.all(factors[:, 0] == 1):
        raise ValueError("Fixed controls must not change")
    before, after = np.empty_like(factors), np.empty_like(factors)
    counts = []
    for i, b in enumerate(BONUSES):
        ref, x, _ = pack(list(positions(b, model, split)))
        counts.append(len(ref))
        for j, k in np.ndindex(weights.shape[1:3]):
            delta = x @ weights[i, j, k]
            before[i, j, k] = drift(ref, delta, 1.)
            if calibrating and j:
                factors[i, j, k] = match(ref, delta, before[i, 0, k])
            after[i, j, k] = drift(ref, delta, factors[i, j, k])
    if calibrating and np.max(np.abs(after - before[:, :1])) > 1e-8:
        raise ValueError("Calibration failed")

    def means(array):
        return {m: round(float(np.average(array[:, j].mean(axis=1), weights=counts)), 10)
                for j, m in enumerate(MODES)}

    return factors, dict(positions=counts, raw=means(before), matched=means(after),
                         max_pair_error=round(float(np.max(np.abs(after - before[:, :1]))), 12))


def plan():
    if trial.plan() != json.loads(trial.SPEC.read_bytes()):
        raise ValueError("Main protocol changed")
    spans = [*trial.TEST, AUDIT, HOLDOUT]
    if any(s + n > b for (s, n), (b, _) in zip(spans, spans[1:])):
        raise ValueError("Deal ranges overlap")
    factors, calibration = measure(trial.PROBE)
    previous = json.loads(probe.RESULT.read_bytes())["pooled"]["all"]
    if sum(calibration["positions"]) != previous["states"] or any(
            abs(previous["measures"][m]["kl"] - v) > 1e-8 for m, v in calibration["raw"].items()):
        raise ValueError("Calibration does not reproduce original probe")
    return dict(source=digest(HERE / "matched.py"), main=digest(trial.SPEC),
                results=digest(trial.RESULT), probe=digest(probe.RESULT),
                calibration=calibration, factors=factors.tolist(), modes=list(MODES),
                bonuses=list(BONUSES), seeds=list(SEEDS), audit=list(AUDIT), holdout=list(HOLDOUT),
                pairs=list(PAIRS), draws=trial.DRAWS, rng=trial.RNG,
                purpose="Exploratory follow-up. Freeze a positive residual multiplier per bonus, "
                        "mode and seed on original reference states without match outcomes. "
                        "Compare matched dynamic and reverse against fixed on fresh deals. "
                        "Same crossed 97.5% intervals as main. Raw controls and within-deal "
                        "changes are descriptive. No new training or promotion.")


def initialize(factors):
    # A dedicated pool for each condition. Never mutate the parent's cached arena.
    arena.matches.cache_clear()
    weights = arena.matches().weights
    weights[:, :-1] *= factors.reshape(len(BONUSES), -1, 1)


def evaluate(factors, jobs):
    first, n = HOLDOUT
    tasks = [(first + i, min(2048, n - i)) for i in range(0, n, 2048)]
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(factors,)) as pool:
        pieces = list(pool.map(arena.chunk, tasks))
    keys, rows = (np.concatenate(items) for items in zip(*pieces))
    if not np.all(np.diff(keys) > 0) or np.any(keys < first) or np.any(keys >= first + n):
        raise ValueError("Invalid deals")
    trace = sha256(keys.astype("<i4").tobytes())
    trace.update(rows.astype("<i2").tobytes())
    totals = {p: rows[:, :, arena.NAMES.index(p), :, :3].sum(axis=(1, 3)) for p in PAIRS}
    return keys, totals, trace.hexdigest()


def summarize(raw, matched, n):
    a, x, h1 = raw
    b, y, h2 = matched
    keys = np.union1d(a, b)
    report = {}
    for p in PAIRS:
        change = np.zeros((len(keys), arena.R), dtype=np.int64)
        change[np.searchsorted(keys, b)] = y[p]
        change[np.searchsorted(keys, a)] -= x[p]
        report[p] = dict(raw=trial.crossed(x[p], n), matched=trial.crossed(y[p], n),
                         change=trial.crossed(change, n),
                         positive_groups=int((y[p].sum(axis=0) > 0).sum()))
    return dict(raw_sha256=h1, matched_sha256=h2, comparisons=report)


def run(mode, jobs):
    spec = plan()
    if mode == "freeze":
        save(SPEC, spec)
        print("Frozen", digest(SPEC), spec["calibration"])
        return
    if spec != json.loads(SPEC.read_bytes()):
        raise ValueError("Frozen calibration changed")
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    factors = np.asarray(spec["factors"])
    _, audit = measure(AUDIT, factors)
    print("Independent KL audit", audit)
    raw = evaluate(np.ones_like(factors), jobs)
    print("Unscaled controls complete")
    matched = evaluate(factors, jobs)
    report = dict(protocol=digest(SPEC), audit=audit, **summarize(raw, matched, HOLDOUT[1]))
    if mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Matched results changed")
    print(mode, report["comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
