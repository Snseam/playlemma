"""Train KL-regularized PP45 policies and a matching zero-penalty control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.pp45_adapt.train import BONUSES, WINDOW, digest, load, save, scores, selected
from benchmarks.pp45_transfer.duel import LOCK, plan as prior
from research.pp45.anchored import WIDTH, Policy, improve, objective, pack, rollouts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = HERE / "policies.json"
SEEDS = (941000001, 942000001, 943000001)
BETAS = (0, 2, 12, 64)
ROUNDS = 4
DEALS = 256
RATE = .012
STEPS = 16


def specification():
    if prior() != json.loads(LOCK.read_bytes()):
        raise ValueError("Unverified reference model")
    files = [HERE / "train.py", ROOT / "research/pp45/anchored.py",
             ROOT / "research/pp45/adapt.py", HERE.parent / "pp45_adapt/train.py"]
    return dict(previous=digest(LOCK), hashes={str(p.relative_to(ROOT)): digest(p) for p in files},
                bonuses=list(BONUSES), seeds=list(SEEDS), seed_span=WINDOW,
                penalties=list(BETAS), rounds=ROUNDS, deals_per_round=DEALS,
                steps=STEPS, initial_rate=RATE, temperature=1,
                selection="At least one starting quad. No rejection on outcomes or actions.",
                update="Fresh sampled self-play both seats. Expected net minus beta KL(pi||ref) "
                       "on current states, one rollout per candidate. Adam lr/sqrt(round).")


def train_one(task):
    b, seed, beta = task
    head = load()["hyper"].bind(b)
    stream = selected(seed)
    w = np.zeros(WIDTH)
    logs = []
    for i in range(1, ROUNDS + 1):
        policy = Policy(b, head, w)
        examples = []
        trace = sha256()
        start = perf_counter()
        for _ in range(DEALS):
            scanned, state = next(stream)
            seed_rng = (seed + scanned - 1) * 1000003 + 7463
            blocks = list(rollouts(state, policy, seed_rng, scores))
            trace.update(np.asarray([scanned, len(blocks)], dtype="<i4").tobytes())
            examples.extend(blocks)
        sampled = perf_counter()
        batch = pack(examples)
        for matrix in batch:
            trace.update(matrix.astype("<f8").tobytes())
        w = improve(w, batch, beta, rate=RATE / np.sqrt(i), steps=STEPS)
        _, _, kl = objective(w, batch, beta)
        logs.append(dict(round=i, scanned=scanned, decisions=len(examples),
                         extra_rollouts=sum(len(x[0]) - 1 for x in examples),
                         data=trace.hexdigest(), train_kl=round(kl, 9),
                         collect_s=round(sampled - start, 5), update_s=round(perf_counter() - sampled, 5)))
    return dict(bonus=b, first=seed, beta=beta, batches=logs, weights=w.tolist())


def tasks():
    return [(b, seed, beta) for seed in SEEDS for b in BONUSES for beta in BETAS]


def records():
    record = json.loads(MODELS.read_bytes())
    if record["config"] != specification():
        raise ValueError("Training configuration changed")
    runs = record["runs"]
    if [(r["bonus"], r["first"], r["beta"]) for r in runs] != tasks():
        raise ValueError("Unexpected policy list")
    return runs


def run(check, jobs):
    spec = specification()
    if check:
        old = records()
    elif MODELS.exists():
        raise FileExistsError("Use check to reproduce frozen parameters")
    start = perf_counter()
    runs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, result in enumerate(pool.map(train_one, tasks())):
            if check:
                np.testing.assert_allclose(old[i]["weights"], result["weights"], rtol=1e-8, atol=1e-8)
                for prev, new in zip(old[i]["batches"], result["batches"], strict=True):
                    if any(prev[k] != new[k] for k in prev if k not in ("collect_s", "update_s")):
                        raise ValueError(f"Different self-play labels at run {i}")
            runs.append(result)
            if len(runs) % len(BETAS) == 0:
                print(len(runs), "policies", round(perf_counter() - start, 2), "s")
    if check:
        print("Reproduced all policies and rollout data")
    else:
        save(MODELS, dict(config=spec, jobs=jobs, wall_s=round(perf_counter() - start, 3), runs=runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
