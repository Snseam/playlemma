"""Lock a target-KL experiment, train the paired policies or replay their updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.pp45_dynamic import matched, trial as prior
from benchmarks.pp45_dynamic.train import (BONUSES, DEALS, RATE, ROUNDS, STEPS, WINDOW,
                                           digest, load, save, scores, selected)
from research.pp45 import target_kl
from research.pp45.anchored import WIDTH, Policy, pack, rollouts
from research.pp45.dynamic import CENTER, penalties, protection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "protocol.json"
FILE = HERE / "policies.json"
SEEDS = tuple(1040000001 + i * 1000000 for i in range(12))
SANITY = (1053000001, 8192)
AUDIT = (1055000001, 16384)
HOLDOUTS = ((1057000001, 262144), (1059000001, 262144))
MODES = ("fixed", "target", "state", "half", "double")
SCALES = dict(fixed=None, target=1., state=1., half=.5, double=2.)
PLAYERS = (*MODES, "posthoc", "reference")
PAIRS = (("target", "fixed"), ("target", "reference"), ("fixed", "reference"),
         ("target", "posthoc"), ("posthoc", "fixed"),
         *((m, "target") for m in MODES[2:]), *((m, "fixed") for m in MODES[2:]))
PRIMARY = PAIRS[:2]
TARGETS = {1: .019, 2: .020, 6: .016, 9: .012}


def plan():
    if prior.plan() != json.loads(prior.SPEC.read_bytes()):
        raise ValueError("Previous experiment changed")
    prev = json.loads(matched.SPEC.read_bytes())
    probe = matched.probe.RESULT
    if (prev["probe"] != digest(probe) or prev["source"] != digest(Path(matched.__file__))
            or prev["main"] != digest(prior.SPEC) or prev["holdout"] != list(matched.HOLDOUT)):
        raise ValueError("Invalid prior calibration inputs")
    records = json.loads(probe.read_bytes())["by_bonus"]
    if {b: round(records[str(b)]["all"]["measures"]["fixed"]["kl"], 3)
            for b in BONUSES} != TARGETS:
        raise ValueError("Targets must come from the prior fixed arm")
    spans = [matched.HOLDOUT, *((s, WINDOW) for s in SEEDS), SANITY, AUDIT, *HOLDOUTS]
    if any(a + n > b for (a, n), (b, _) in zip(spans, spans[1:])):
        raise ValueError("Overlapping deals")
    files = (Path(__file__), Path(target_kl.__file__), matched.SPEC, prior.SPEC, probe,
             HERE.parent / "pp45_adapt/breakdown.py")
    return dict(hashes={str(p.relative_to(ROOT)): digest(p) for p in files},
                training_seeds=list(SEEDS), span=WINDOW, bonuses=list(BONUSES), scales=SCALES,
                targets={str(b): v for b, v in TARGETS.items()}, initial_beta=CENTER,
                limits=[target_kl.MIN_BETA, target_kl.MAX_BETA], attempts=target_kl.ATTEMPTS,
                tolerance=target_kl.TOLERANCE, rounds=ROUNDS, deals=DEALS, rate=RATE, steps=STEPS,
                control="Retry the same batch from its incoming weights. Adjust beta in log "
                        "space to hit mean KL to the frozen rule policy. Keep the closest. "
                        "State uses the prior dynamic schedule normalized to mean one. "
                        "Posthoc rescales only the final fixed residual on its last batch.",
                sanity=list(SANITY), audit=list(AUDIT), holdouts=[list(p) for p in HOLDOUTS],
                pairs=[list(p) for p in PAIRS], primary=[list(p) for p in PRIMARY],
                draws=prior.DRAWS, rng=prior.RNG,
                tracking="On independent reference decisions, target must have lower mean "
                         "absolute relative KL error than fixed and at least 75% of the 48 "
                         "policies within 20% of their rule target. Equal policy weights.",
                strength="No selection. Target vs fixed and vs reference must both have "
                         "positive lower bounds on net. Paired whole deals crossed with "
                         "training groups, equal weights for seats, bonuses, seeds and deals. "
                         "97.5% two-sided percentile intervals, Bonferroni 95% family. "
                         "All other comparisons, wins, components and splits descriptive.")


def verify():
    if plan() != json.loads(SPEC.read_bytes()):
        raise ValueError("Training plan changed")


def collect(deals, bonus, head, w):
    policy = Policy(bonus, head, w)
    examples = []
    for deal_seed, state in deals:
        examples.extend(rollouts(state, policy, deal_seed * 1000003 + 7463, scores))
    batch = pack(examples)
    trace = sha256()
    for a in batch:
        trace.update(a.astype("<f8").tobytes())
    return batch, dict(decisions=len(examples), extra=sum(len(e[0]) - 1 for e in examples),
                       data=trace.hexdigest())


def train_group(task):
    bonus, seed = task
    model = load()["hyper"]
    head, old = model.bind(bonus), model.bind(10)
    stream = selected(seed)
    weights = {m: np.zeros(WIDTH) for m in MODES}
    logs = {m: [] for m in MODES}
    sampling = {m: 0. for m in MODES}
    fitting = {m: 0. for m in MODES}
    deals_hash = sha256()
    for i in range(1, ROUNDS + 1):
        deals = [(seed + offset - 1, state) for offset, state in (next(stream) for _ in range(DEALS))]
        deals_hash.update(np.asarray([s for s, _ in deals], dtype="<i4").tobytes())
        for mode in MODES:
            # The first batch is identical for all arms, including sampled continuations.
            if i > 1 or mode == "fixed":
                start = perf_counter()
                batch, info = collect(deals, bonus, head, weights[mode])
                elapsed = perf_counter() - start
            sampling[mode] += elapsed
            start = perf_counter()
            relative = None
            if mode == "state":
                score = protection(batch[0], batch[1], old.output)[0]
                relative = penalties(score, "dynamic", seed) / CENTER
            target = None if mode == "fixed" else TARGETS[bonus] * SCALES[mode]
            fit = target_kl.adjust(weights[mode], batch, target=target, relative=relative,
                                   rate=RATE / np.sqrt(i), steps=STEPS)
            fitting[mode] += perf_counter() - start
            weights[mode] = fit.weights
            logs[mode].append(dict(**info, beta=fit.beta, kl=fit.kl, trials=[list(t) for t in fit.trials]))
            if i == ROUNDS and mode == "fixed":
                ref, x, _ = batch
                factor = matched.match(ref, x @ fit.weights, TARGETS[bonus])
                weights["posthoc"] = fit.weights * factor
    return dict(bonus=bonus, seed=seed, deals=deals_hash.hexdigest(), batches=logs,
                weights={m: w.tolist() for m, w in weights.items()}, factor=factor,
                seconds=dict(sampling=sampling, fitting=fitting))


def tasks():
    return [(b, s) for s in SEEDS for b in BONUSES]


def validate(groups):
    if [(g["bonus"], g["seed"]) for g in groups] != tasks():
        raise ValueError("Incomplete training groups")
    for seed in SEEDS:
        if len({g["deals"] for g in groups if g["seed"] == seed}) != 1:
            raise ValueError("Unmatched training deals")
    for g in groups:
        if len({g["batches"][m][0]["data"] for m in MODES}) != 1:
            raise ValueError("Different starting data")
        for mode in MODES:
            if len(g["batches"][mode]) != ROUNDS:
                raise ValueError("Missing batch")
            for row in g["batches"][mode]:
                if mode == "fixed":
                    if row["beta"] != CENTER or len(row["trials"]) != 1:
                        raise ValueError("Changed control")
                else:
                    target = TARGETS[g["bonus"]] * SCALES[mode]
                    if [row["beta"], row["kl"]] != min(row["trials"], key=lambda x: abs(x[1]/target - 1)):
                        raise ValueError("Unexpected feedback choice")
        np.testing.assert_array_equal(g["weights"]["posthoc"],
                                      np.asarray(g["weights"]["fixed"]) * g["factor"])


def read():
    verify()
    data = json.loads(FILE.read_bytes())
    if data["protocol"] != digest(SPEC):
        raise ValueError("Wrong policy archive")
    validate(data["groups"])
    return data["groups"]


def run(mode, jobs):
    if mode == "freeze":
        save(SPEC, plan())
        print("Frozen", digest(SPEC))
        return
    verify()
    if mode == "train" and FILE.exists():
        raise FileExistsError(FILE)
    expected = read() if mode == "check" else None
    groups = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, group in enumerate(pool.map(train_group, tasks())):
            if expected is not None:
                for key in group.keys() - {"seconds"}:
                    if group[key] != expected[i][key]:
                        raise ValueError(f"Training replay differs at {i}, {key}")
            groups.append(group)
            if len(groups) % len(BONUSES) == 0:
                print(len(groups), "groups", round(perf_counter() - start, 2), "s")
    validate(groups)
    if mode == "train":
        save(FILE, dict(protocol=digest(SPEC), jobs=jobs, wall_s=perf_counter() - start, groups=groups))
    print(mode, len(groups) * len(MODES), "policies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
