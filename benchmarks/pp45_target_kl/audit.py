"""Measure realized KL on public reference decisions never used by the optimizer."""
import argparse
import json

import numpy as np

from research.pp45.anchored import log_policy
from .arena import policies
from .train import (AUDIT, BONUSES, HERE, PLAYERS, SCALES, SEEDS, TARGETS, digest,
                    load, matched, pack, read, save)

RESULT = HERE / "audit.json"


def metrics(ref, features, weights, target):
    logits = ref + features @ weights
    logs = log_policy(logits)
    kl = float((np.exp(logs) * (logs - ref)).sum(axis=1).mean())
    changed = float((logits.argmax(axis=1) != ref.argmax(axis=1)).mean())
    return dict(target=target, kl=kl, error=abs(kl / target - 1), changed=changed)


def aggregate(rows):
    errors = np.array([r["error"] for r in rows])
    return dict(count=len(rows), within20=int((errors <= .2).sum()),
                mean_error=float(errors.mean()), worst_error=float(errors.max()),
                mean_kl=float(np.mean([r["kl"] for r in rows])),
                mean_changed=float(np.mean([r["changed"] for r in rows])))


def evaluate():
    from .trial import LOCK, verify
    verify()
    model = load()["hyper"]
    weights = policies()
    counts = {}
    data = {m: [] for m in PLAYERS[:-1]}
    for i, b in enumerate(BONUSES):
        ref, x, _ = pack(list(matched.positions(b, model, AUDIT)))
        counts[str(b)] = len(ref)
        for j, mode in enumerate(data):
            goal = TARGETS[b] * (SCALES.get(mode) or 1.)
            for seed, w in zip(SEEDS, weights[i, j], strict=True):
                data[mode].append(dict(bonus=b, seed=seed, **metrics(ref, x, w, goal)))
    summary = {m: aggregate(rows) for m, rows in data.items()}
    groups = read()
    training = {}
    for mode, scale in SCALES.items():
        rows = [(row, TARGETS[g["bonus"]] * (scale or 1.)) for g in groups for row in g["batches"][mode]]
        errors = np.array([abs(row["kl"] / t - 1) for row, t in rows])
        training[mode] = dict(batches=len(rows), mean_error=float(errors.mean()),
                              within3=int((errors <= .03).sum()), within20=int((errors <= .2).sum()),
                              mean_trials=float(np.mean([len(row["trials"]) for row, _ in rows])),
                              beta_percentiles=np.percentile([row["beta"] for row, _ in rows],
                                                             [0, 25, 50, 75, 100]).tolist())
    target = summary["target"]
    passed = (target["within20"] >= .75 * target["count"]
              and target["mean_error"] < summary["fixed"]["mean_error"])
    return dict(lock=digest(LOCK), positions=counts, training=training, summary=summary,
                tracking_passed=passed, records=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check"))
    args = parser.parse_args()
    if args.mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    report = evaluate()
    if args.mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Reference-state audit differs")
    print(args.mode, report["positions"], report["summary"], report["tracking_passed"])
