"""Four PP45 transfer strategies plus matched controls, using only local data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.pp45_transfer.duel import LOCK, plan as previous
from benchmarks.pp45_transfer.data import PLAN, scores
from benchmarks.pp45_transfer.train import digest, load, save
from research.pp45.adapt import episode, initial, update
from research.pp45.transfer import Adapter
from pp45.engine import deal

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "heads.npz"
LOG = HERE / "training.json"
BONUSES = tuple(PLAN["test"]["bonuses"])
REPEATS = (931000001, 932000001, 933000001)
WINDOW = 100000
BUDGETS = (128, 512, 1024)
REFERENCE = 4096
KINDS = ("scratch", "old", "tuned", "plain", "direct")
OPT = dict(epochs=12, batch=128, rate=.002)
NAMES = ("hidden", "bias", "output")


def config():
    if json.loads(LOCK.read_bytes()) != previous():
        raise ValueError("Previous protocol mismatch")
    return dict(previous=digest(LOCK), train=digest(HERE / "train.py"),
                adapt=digest(HERE.parents[1] / "research/pp45/adapt.py"),
                bonuses=list(BONUSES), seeds=list(REPEATS), window=WINDOW,
                kinds=list(KINDS), budgets=list(BUDGETS), scratch_reference=REFERENCE,
                optimizer=OPT, sampling="Starting deals with at least one quad; no result filter")


def quad(hand):
    return any(hand.count(r) == 4 for r in hand)


def selected(first):
    for offset in range(WINDOW):
        state = deal(first + offset)
        if any(map(quad, state.hands)):
            yield offset + 1, state
    raise ValueError("Exhausted seed window")


def key(kind, bonus, first, n):
    return f"{kind}_{bonus}_{first}_{n}"


def train_one(task):
    kind, b, first, levels = task
    model = initial(load(), kind, b, first)
    stream = selected(first)
    spent = 0
    rows, rewards = [], []
    trace = sha256()
    reports, arrays = {}, {}
    for n in levels:
        start = perf_counter()
        decisions = branches = active = 0
        for _ in range(n - spent):
            scanned, state = next(stream)
            blocks = list(episode(state, b, model, scores))
            active += bool(blocks)
            trace.update(np.asarray([scanned, len(blocks)], dtype="<i4").tobytes())
            for x, y in blocks:
                decisions += 1
                branches += len(y)
                rows.append(x)
                rewards.append(y)
                trace.update(x.astype("<f8").tobytes())
                trace.update(y.astype("<f8").tobytes())
        collected = perf_counter()
        x = np.vstack(rows)
        model, steps = update(model, x, np.concatenate(rewards), first + n, **OPT)
        elapsed = perf_counter() - collected
        name = key(kind, b, first, n)
        for k in NAMES:
            arrays[name + "_" + k] = getattr(model, k)
        reports[name] = dict(cumulative_deals=n, scanned=scanned, new_deals=n - spent,
                             new_active=active, new_decisions=decisions, new_rollouts=branches,
                             replay_rows=len(x), steps=steps, data_sha256=trace.hexdigest(),
                             collect_s=round(collected - start, 5), fit_s=round(elapsed, 5))
        spent = n
    return reports, arrays


def tasks():
    for kind in KINDS:
        levels = BUDGETS + ((REFERENCE,) if kind == "scratch" else ())
        for first in REPEATS:
            for b in BONUSES:
                yield kind, b, first, levels


def trained():
    record = json.loads(LOG.read_bytes())
    if record["config"] != config() or record["weights"] != digest(WEIGHTS):
        raise ValueError("Mismatched adaptation code or weights")
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return {k: Adapter(*(data[k + "_" + p] for p in NAMES)) for k in record["runs"]}


def run(check, jobs):
    spec = config()
    if check:
        expected = trained()
        logs = json.loads(LOG.read_bytes())["runs"]
    elif LOG.exists() or WEIGHTS.exists():
        raise FileExistsError("Use check for existing weights")
    start = perf_counter()
    runs, arrays = {}, {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (reports, snapshots) in enumerate(pool.map(train_one, tasks()), 1):
            runs.update(reports)
            arrays.update(snapshots)
            if check:
                for k, log in reports.items():
                    if any(log[v] != logs[k][v] for v in log if v not in ("collect_s", "fit_s")):
                        raise ValueError(f"Training or data changed for {k}")
                    for p in NAMES:
                        np.testing.assert_allclose(snapshots[k + "_" + p], getattr(expected[k], p),
                                                   atol=1e-8, rtol=1e-8)
            if i % len(BONUSES) == 0:
                print(i, "runs", next(iter(reports)), round(perf_counter() - start, 2), "s")
    if check:
        if runs.keys() != logs.keys():
            raise ValueError("Different checkpoints")
        print("Data, self-play and checkpoints reproduced", len(runs))
    else:
        total = round(perf_counter() - start, 3)
        with WEIGHTS.open("xb") as f:
            np.savez_compressed(f, **arrays)
        save(LOG, dict(config=spec, weights=digest(WEIGHTS), jobs=jobs, wall_s=total, runs=runs))
        print("Checkpoints written", len(runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
