"""Predeclare transfer, ablations and fresh holdouts before fitting the new network."""
import argparse
import json
from pathlib import Path

from benchmarks.pp45_unseen import design as prev, feasibility, replication, trial
from benchmarks.pp45_unseen.design import (BATCH, MARGIN, REFERENCES, SEEDS, SOURCE,
                                          allocate, deal, digest, hands, save)
from research.pp45 import successor as sf
from research.pp45.unseen import Rule

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "protocol.json"
PART = HERE / "partition.json"
FRESH = (Rule(7, 0), Rule(3, 25))
RULES = (*prev.RULES, *FRESH)
AUDIT = (1231000001, 1024)
TIME = (1232000001, 256)
TEST = ((1233000001, 131072), (1234000001, 131072))
BUDGETS = (256, 1024)
MODES = ("focus", "all", "free")
FAST = ("mix", "focus256", "focus1024")
PAIRS = tuple((a, b) for a in FAST for b in REFERENCES) + (
    ("mix", "oldzero"), ("sf", "oldzero"), ("mix", "sf"),
    ("focus1024", "old1024"), ("focus1024", "mix"), ("focus1024", "free1024"),
    ("focus1024", "all1024"), ("all1024", "old1024"), ("all1024", "mix"),
    ("all1024", "scratch8192"), ("all1024", "kl4096"),
    ("old1024", "scratch8192"), ("old1024", "kl4096"), ("oldzero", "scratch8192"))
PRIMARY = ("focus1024", "old1024")


def plan():
    trial.verify()
    if (len(set(RULES)) != len(RULES) or any(r.extra == 15 for r in FRESH)
            or sf.SOURCE != SOURCE or len(FAST) != len(prev.FAST)):
        raise ValueError("Invalid rule set or incompatible confidence thresholds")
    sources = [Path(sf.__file__), HERE/"design.py", HERE/"train.py", trial.LOCK,
               trial.RESULT, replication.SPEC, feasibility.SPEC, Path(trial.__file__),
               Path(prev.__file__), Path(trial.arena.__file__)]
    return dict(hashes={str(p.relative_to(ROOT)): digest(p) for p in sources},
                source=vars(SOURCE), source_deals=list(prev.EVENT), config=sf.CONFIG,
                rules=[r.key for r in RULES], new_pairs=[r.key for r in FRESH],
                training_seeds=list(SEEDS), budgets=list(BUDGETS), modes=list(MODES),
                batch=BATCH, mixture=sf.MIX, tv=sf.TV, betas=[2, 0],
                audit=list(AUDIT), timing=list(TIME), test=[list(t) for t in TEST],
                pairs=[list(p) for p in PAIRS], margins=MARGIN, draws=prev.DRAWS, rng=prev.RNG,
                learning="Old (10,15) counterfactual labels only. Predict signed advantages for "
                  "cards, bombs and shutout plus absolute win probability. Equal mix of net "
                  "advantage and prior hyper + event. Focused branches only if top move changes "
                  "or TV>=0.10, plus all decisions on every fifth training deal. No test tuning.",
                controls="Reuse eight paired training streams and frozen previous baselines, "
                  "refit prior methods on the two additional rules. Focus and free have the "
                  "same filter. All uses every branch. Greedy public actions at evaluation.",
                primary="Focused 1024 vs previous 1024: require one-sided 95% paired bootstrap "
                  "net lower bound >0 on EACH of (10,0),(5,0), and >=-0.002 on all other rules; "
                  "win lower bound >=49.95% on all six. Intersection-union. Two batches pooled. "
                  "No claim for individual rule superiority from this joint test.",
                benchmark="Separately apply prior .05/3 lower bounds at zero/256/1024 against "
                  "BOTH references on ALL six rules. Other contrasts descriptive two-sided "
                  "95%. Resample deals and downstream groups with their crossing intact.")


def partition():
    seen = {hands(deal(s)) for x in prev.PLAN.values() for s in range(x["first"], x["first"]+x["deals"])}
    for first in prev.read():
        seen.update(hands(deal(k)) for k in prev.seeds(int(first)))
    for p in (replication.SPEC, feasibility.SPEC):
        s = json.loads(p.read_bytes())["split"]
        excluded = set(s["exclude"])
        seen.update(hands(deal(k)) for k in range(s["first"], s["stop"]) if k not in excluded)
    spans = [allocate(seen, *AUDIT, True), allocate(seen, *TIME), *(allocate(seen, *s) for s in TEST)]
    return dict(protocol=digest(SPEC), splits=spans)


def verify():
    if plan() != json.loads(SPEC.read_bytes()) or json.loads(PART.read_bytes())["protocol"] != digest(SPEC):
        raise ValueError("Study inputs changed")


def keys(first):
    s = next(x for x in json.loads(PART.read_bytes())["splits"] if x["first"] == first)
    excluded = set(s["exclude"])
    ids = [k for k in range(first, s["stop"]) if k not in excluded
           and (not s["quad"] or any(map(prev.quad, deal(k).hands)))]
    if len(ids) != s["count"]:
        raise ValueError("Wrong partition size")
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    if parser.parse_args().mode == "freeze":
        save(SPEC, plan())
        save(PART, partition())
    else:
        verify()
        if partition() != json.loads(PART.read_bytes()):
            raise ValueError("Changed deal split")
    print(digest(SPEC), [len(s["exclude"]) for s in json.loads(PART.read_bytes())["splits"]])
