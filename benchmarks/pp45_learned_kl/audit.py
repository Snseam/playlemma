"""Inspect chosen targets and actual drift on previously unseen reference decisions."""
import argparse
import json

import numpy as np

from benchmarks.pp45_target_kl.audit import metrics
from . import train
from .design import AUDIT, BONUSES, GRID, HERE, MODES, base, digest, exclusions, save

RESULT = HERE / "audit.json"


def positions(b, model, excluded):
    start, n = AUDIT
    for last in [*sorted(excluded), start+n]:
        if last > start:
            yield from base.matched.positions(b, model, (start, last-start))
        start = last+1


def evaluate():
    from .trial import LOCK, verify
    verify()
    model = base.load()["hyper"]
    groups = train.load()
    excluded = exclusions(AUDIT)
    summary = {}
    for b in BONUSES:
        ref, x, _ = base.pack(list(positions(b, model, excluded)))
        subset = [g for g in groups if g["bonus"] == b]
        modes = {}
        for m in MODES:
            schedules = [[row["target"] for row in g["batches"][m]] for g in subset]
            results = [metrics(ref, x, np.asarray(g["weights"][m]), seq[-1] or base.TARGETS[b])
                       for g, seq in zip(subset, schedules, strict=True)]
            modes[m] = dict(kl=float(np.mean([r["kl"] for r in results])),
                            changed=float(np.mean([r["changed"] for r in results])),
                            switches=sum(a != z for seq in schedules for a, z in zip(seq, seq[1:])),
                            varying=sum(len(set(seq)) > 1 for seq in schedules),
                            within20=sum(r["error"] <= .2 for r in results) if m != "fixed" else None,
                            mean_schedule=np.mean(schedules, axis=0).tolist() if m != "fixed" else None,
                            final_counts=[sum(seq[-1] == t for seq in schedules) for t in GRID]
                            if m not in ("fixed", "standard") else None)
        summary[str(b)] = dict(states=len(ref), modes=modes)
    return dict(lock=digest(LOCK), deals=AUDIT[1]-len(excluded), by_bonus=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check"))
    args = parser.parse_args()
    if args.mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    report = evaluate()
    if args.mode == "test":
        save(RESULT, report)
    elif json.loads(RESULT.read_bytes()) != report:
        raise ValueError("KL audit changed")
    print(args.mode, report["deals"], "deals", sum(r["states"] for r in report["by_bonus"].values()), "states")
