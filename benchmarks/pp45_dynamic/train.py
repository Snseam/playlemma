"""Matched fresh PP45 training. Only the assignment of KL coefficients varies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.pp45_kl import duel
from benchmarks.pp45_kl.train import (BONUSES, DEALS, RATE, ROUNDS, STEPS, WINDOW,
                                      digest, load, save, scores, selected)
from research.pp45.anchored import WIDTH, Policy, objective, pack, rollouts
from research.pp45.dynamic import CENTER, MODES, SPAN, penalties, protection, update

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILE = HERE / "policies.json"
SEEDS = tuple(1010000001 + i * 1000000 for i in range(12))


def plan():
    if duel.plan() != json.loads(duel.SPEC.read_bytes()):
        raise ValueError("Previous protocol changed")
    source = [HERE / "train.py", ROOT / "research/pp45/dynamic.py", duel.SPEC]
    return dict(hashes={str(p.relative_to(ROOT)): digest(p) for p in source},
                seeds=list(SEEDS), span=WINDOW, bonuses=list(BONUSES), modes=list(MODES),
                center=CENTER, half_width=SPAN, rounds=ROUNDS, deals=DEALS, rate=RATE, steps=STEPS,
                formula="Midrank of (1 - TV(current,10)) * current top-two probability gap. "
                        "No rewards or hidden cards enter the coefficient. No inference-time change.")


def train_one(task):
    bonus, seed, mode = task
    hyper = load()["hyper"]
    head, old = hyper.bind(bonus), hyper.bind(10)
    if not np.array_equal(head.hidden, old.hidden) or not np.array_equal(head.bias, old.bias):
        raise ValueError("Rule reconstruction requires shared hidden features")
    w = np.zeros(WIDTH)
    stream = selected(seed)
    batches = []
    for i in range(1, ROUNDS + 1):
        policy = Policy(bonus, head, w)
        data = []
        trace = sha256()
        start = perf_counter()
        for _ in range(DEALS):
            scanned, state = next(stream)
            blocks = list(rollouts(state, policy, (seed + scanned - 1) * 1000003 + 7463, scores))
            trace.update(np.asarray([scanned, len(blocks)], dtype="<i4").tobytes())
            data.extend(blocks)
        sampled = perf_counter()
        batch = pack(data)
        for matrix in batch:
            trace.update(matrix.astype("<f8").tobytes())
        score, tv, gap = protection(batch[0], batch[1], old.output)
        beta = penalties(score, mode, seed + i * 101 + bonus * 1009)
        if not np.isclose(beta.mean(), CENTER, rtol=0, atol=1e-12):
            raise ValueError("Mean constraint changed")
        w = update(w, batch, beta, rate=RATE / np.sqrt(i), steps=STEPS)
        _, _, kl = objective(w, batch, beta[:, None])
        order = score.argsort()
        q = len(order) // 4
        batches.append(dict(round=i, scanned=scanned, decisions=len(data),
                            extra_rollouts=sum(len(x[0]) - 1 for x in data),
                            data=trace.hexdigest(), beta_hash=sha256(beta.astype("<f8").tobytes()).hexdigest(),
                            mean=round(float(beta.mean()), 10), low_quartile=round(float(beta[order[:q]].mean()), 8),
                            high_quartile=round(float(beta[order[-q:]].mean()), 8),
                            tv=round(float(tv.mean()), 8), gap=round(float(gap.mean()), 8),
                            kl=round(kl, 9), collect_s=round(sampled - start, 5),
                            update_s=round(perf_counter() - sampled, 5)))
    return dict(bonus=bonus, seed=seed, mode=mode, batches=batches, weights=w.tolist())


def tasks():
    return [(b, s, k) for s in SEEDS for b in BONUSES for k in MODES]


def validate(runs):
    if [(r["bonus"], r["seed"], r["mode"]) for r in runs] != tasks():
        raise ValueError("Unexpected runs")
    for i in range(0, len(runs), len(MODES)):
        group = runs[i:i + len(MODES)]
        if len({r["batches"][0]["data"] for r in group}) != 1:
            raise ValueError("Different first batch")
        if len({tuple(t["scanned"] for t in r["batches"]) for r in group}) != 1:
            raise ValueError("Different starting deals")
        if any(t["mean"] != CENTER for r in group for t in r["batches"]):
            raise ValueError("Unmatched coefficients")


def read():
    data = json.loads(FILE.read_bytes())
    if data["plan"] != plan():
        raise ValueError("Unverified training inputs")
    validate(data["runs"])
    return data["runs"]


def run(check, jobs):
    setup = plan()
    if check:
        expected = read()
    elif FILE.exists():
        raise FileExistsError("Use check to reproduce")
    start = perf_counter()
    runs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, r in enumerate(pool.map(train_one, tasks())):
            if check:
                np.testing.assert_allclose(expected[i]["weights"], r["weights"], atol=1e-8, rtol=1e-8)
                for a, b in zip(expected[i]["batches"], r["batches"], strict=True):
                    if any(a[k] != b[k] for k in a if k not in ("collect_s", "update_s")):
                        raise ValueError("Rollout or schedule changed")
            runs.append(r)
            if len(runs) % (len(BONUSES) * len(MODES)) == 0:
                print(len(runs), "policies", round(perf_counter() - start, 2), "s")
    validate(runs)
    if not check:
        save(FILE, dict(plan=setup, wall_s=round(perf_counter() - start, 3), jobs=jobs, runs=runs))
    print("Reproduced" if check else "Trained", len(runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
