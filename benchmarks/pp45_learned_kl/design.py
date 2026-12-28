"""Predeclare disjoint teaching, new training and test hands for learned KL targets."""
import argparse
import json
from pathlib import Path

from benchmarks.pp45_target_kl import replication, split, train as base, trial
from benchmarks.pp45_target_kl.train import BONUSES, digest, save

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "protocol.json"
GRID = (.004, .008, .012, .016, .024, .040)
SANITY = (1081000001, 8192)
TEACH = (1083000001, 262144)
AUDIT = (1161000001, 16384)
TEST = ((1163000001, 262144), (1165000001, 262144))
LEARNED = ("global", "rule", "stage", "dynamic")
MODES = ("fixed", "standard", *LEARNED)
PRIMARY = (("rule", "standard"), ("dynamic", "rule"), ("dynamic", "standard"),
           ("rule", "fixed"), ("dynamic", "fixed"))
PAIRS = (*PRIMARY, ("rule", "global"), ("stage", "rule"), ("dynamic", "stage"),
         ("rule", "reference"), ("dynamic", "reference"), ("global", "standard"))


def history():
    trial.verify()
    if replication.lock() != json.loads(replication.LOCK.read_bytes()):
        raise ValueError("Previous replication changed")
    seen = set()
    for seed in (*base.prior.SEEDS, *base.SEEDS, *split.read()[0]["training_seeds"]):
        seen.update(split.training(seed))
    for span in (base.prior.PROBE, base.prior.SANITY, *base.prior.TEST, base.matched.AUDIT,
                 base.matched.HOLDOUT, base.SANITY, base.AUDIT, *base.HOLDOUTS, split.TEST):
        split.scan(seen, *span)
    return seen


def allocate(seen, start, end, count):
    selected = []
    for first in range(start, end, 1000000):
        if first + base.WINDOW > end:
            break
        keys = split.training(first)
        if len(set(keys)) == len(keys) and seen.isdisjoint(keys):
            seen.update(keys)
            selected.append(first)
            if len(selected) == count:
                return selected
    raise ValueError("Too few disjoint training windows")


def plan():
    seen = history()
    previous = len(seen)
    split.scan(seen, *SANITY)
    teachers = allocate(seen, 1090000001, 1130000001, 24)
    sessions = allocate(seen, 1130000001, 1160000001, 12)
    splits = {}
    for first, n in (TEACH, AUDIT, *TEST):
        splits[str(first)] = dict(count=n, exclude=split.scan(seen, first, n))
    return dict(source=digest(HERE / "design.py"), previous=digest(replication.LOCK),
                previous_hands=previous, teachers=teachers, sessions=sessions,
                bonuses=list(BONUSES), grid=list(GRID), modes=list(MODES), splits=splits,
                sanity=list(SANITY), development=list(TEACH), audit=list(AUDIT),
                test=[list(p) for p in TEST], pairs=[list(p) for p in PAIRS],
                primary=[list(p) for p in PRIMARY], draws=10000, rng=621729,
                teaching="24 traces per bonus, four rounds. At each round try all six targets "
                         "from identical weights and self-play labels, carry (trace+round-1) mod 6. "
                         "Learn from greedy whole-game net against the untrained rule policy on "
                         "development hands. No access to audit or test outcomes.",
                model="Global mean, per-rule mean, rule-by-round means shrunk halfway toward "
                      "rule, then pooled ridge on within-cell standardized incoming KL, beta=2 "
                      "KL, estimated gain and downside RMS. Ridge penalty n/4. Max predicted "
                      "net, ties prefer lower requested KL. Freeze before new training.",
                evaluation="Two batches pooled. Seat swaps paired, equal weight for deals, bonuses "
                           "and 12 matched retrains. Resample whole deals and training groups "
                           "independently with their cross intact. 99% two-sided percentile "
                           "intervals for five net comparisons (Bonferroni family 95%). "
                           "Rule must beat standard and fixed. Dynamic must beat rule, standard "
                           "and fixed. Each applicable lower bound > 0. Other contrasts diagnostic.")


def read():
    data = json.loads(SPEC.read_bytes())
    if (data["source"] != digest(HERE / "design.py") or data["previous"] != digest(replication.LOCK)
            or replication.lock() != json.loads(replication.LOCK.read_bytes())):
        raise ValueError("Changed study inputs")
    return data


def exclusions(span):
    config = read()["splits"][str(span[0])]
    if config["count"] != span[1]:
        raise ValueError("Changed deal count")
    return set(config["exclude"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    if args.mode == "freeze" and SPEC.exists():
        raise FileExistsError(SPEC)
    data = plan()
    if args.mode == "freeze":
        save(SPEC, data)
    elif data != read():
        raise ValueError("Deal partition changed")
    print(args.mode, digest(SPEC), {k: len(v["exclude"]) for k, v in data["splits"].items()})
