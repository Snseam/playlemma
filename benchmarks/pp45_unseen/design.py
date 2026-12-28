"""Pre-register a transfer test on unseen PP45 reward pairs, before target training."""
import argparse
import json
from pathlib import Path

from benchmarks.pp45_adapt.train import quad
from benchmarks.pp45_target_kl.split import hands
from benchmarks.pp45_transfer.data import PLAN
from benchmarks.pp45_transfer.duel import LOCK as ORIGINAL, plan as original_plan
from benchmarks.pp45_transfer.train import MODELS, digest, save
from research.pp45.unseen import Rule
from pp45.engine import deal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "protocol.json"
SPLIT = HERE / "partition.json"
SOURCE = Rule(10, 15)
RULES = (Rule(5, 15), Rule(10, 0), Rule(5, 0), Rule(5, 30))
SEEDS = tuple(1210000001 + i * 1000000 for i in range(8))
EVENT = (1200000001, 8192)
PROFILE = (1220000001, 256)
TEST = ((1221000001, 131072), (1222000001, 131072))
SCRATCH = (256, 1024, 4096, 8192)
BATCH = 256
RL = (256, 1024, 4096)
FAST = ("zero", "kl256", "kl1024")
REFERENCES = ("scratch8192", "kl4096")
CONTROLS = ("old", "direct", "hyper", "free1024", "scratch256", "scratch1024", "scratch4096")
PAIRS = tuple((m, r) for m in FAST + CONTROLS for r in REFERENCES) + (
    ("zero", "old"), ("zero", "hyper"), ("hyper", "old"), ("hyper", "direct"),
    ("kl256", "zero"), ("kl1024", "zero"), ("kl1024", "free1024"),
    ("kl4096", "scratch8192"), ("scratch8192", "scratch4096"),
    ("kl256", "scratch256"), ("kl1024", "scratch1024"))
MARGIN = dict(net=.002, win=.0005)
DRAWS = 12000
RNG = 741296
RIDGE = 100
SOURCE_FILES = ("research/pp45/unseen.py", "research/pp45/anchored.py", "research/pp45/adapt.py",
                "benchmarks/pp45_adapt/train.py", "benchmarks/pp45_adapt/calibrate.py",
                "benchmarks/pp45_target_kl/split.py", "benchmarks/pp45_kl/train.py")


def plan():
    if original_plan() != json.loads(ORIGINAL.read_bytes()):
        raise ValueError("Original transfer weights or code changed")
    known = {Rule(b, 15) for phase in PLAN.values() for b in phase["bonuses"]}
    if known.intersection(RULES) or len(set(RULES)) != len(RULES):
        raise ValueError("Rules must be new to all prior transfer partitions")
    paths = [HERE / "design.py", HERE / "train.py", MODELS, ORIGINAL, *(ROOT / f for f in SOURCE_FILES)]
    return dict(hashes={str(p.relative_to(ROOT)): digest(p) for p in paths},
                rules=[vars(r) for r in RULES], source=vars(SOURCE), training=list(SEEDS),
                event=list(EVENT), ridge=RIDGE, batch=BATCH, scratch=list(SCRATCH), kl=list(RL),
                profile=list(PROFILE), holdouts=[list(x) for x in TEST],
                pairs=[list(p) for p in PAIRS], fast=list(FAST), references=list(REFERENCES),
                margins=MARGIN, draws=DRAWS, rng=RNG,
                training_design="One source-only signed shutout event predictor. Frozen E7 and "
                "existing rule heads. Eight fresh paired downstream fits. All training uses "
                "initial quads, same prefixes per group. No tuning on held-out rules. "
                "Scratch is a fresh ranker, not a new E7. Direct/hyper read only bomb points. "
                "Old uses 10 even at endings. All others use the correct exact ending solver.",
                primary="Earliest of zero/256/1024 independently clearing both fixed references "
                "on EVERY rule in pooled natural deals: net >= -0.002 per game and win rate "
                ">= 49.95%, using one-sided bootstrap lower bounds (alpha .05/3 per budget, "
                "intersection-union within budget). No averaging away a failing rule. "
                "Margins are study tolerances, not a promotion or optimality claim.",
                secondary="Report paired two-sided 95% descriptive intervals, score components, "
                "worst rule, matched seed variation and isolated latency. Crossed resampling "
                "of whole deals and training groups. Rule pairs and both seats stay together. "
                "No new opponent or stage selected after play.")


def verify():
    if plan() != json.loads(SPEC.read_bytes()):
        raise ValueError("Changed protocol inputs")


def allocate(seen, first, count, require_quad=False):
    rejected = []
    kept = 0
    for seed in range(first, first + 1000000):
        state = deal(seed)
        if require_quad and not any(map(quad, state.hands)):
            continue
        key = hands(state)
        if key in seen:
            rejected.append(seed)
        else:
            seen.add(key)
            kept += 1
        if kept == count:
            return dict(first=first, stop=seed+1, count=count, exclude=rejected, quad=require_quad)
    raise ValueError("No room for split")


def partition():
    # Exclude natural deals used for the inherited heads, irrespective of seat/turn.
    seen = {hands(deal(s)) for x in PLAN.values() for s in range(x["first"], x["first"]+x["deals"])}
    specs = [allocate(seen, *EVENT, True), *(allocate(seen, s, SCRATCH[-1], True) for s in SEEDS),
             allocate(seen, *PROFILE), *(allocate(seen, *span) for span in TEST)]
    if any(x["stop"] > y["first"] for x, y in zip(specs, specs[1:])):
        raise ValueError("Overlapping seed windows")
    return dict(protocol=digest(SPEC), splits={str(s["first"]): s for s in specs})


def read():
    data = json.loads(SPLIT.read_bytes())
    if data["protocol"] != digest(SPEC):
        raise ValueError("Partition belongs to another protocol")
    return data["splits"]


def seeds(first):
    spec = read()[str(first)]
    excluded = set(spec["exclude"])
    for seed in range(first, spec["stop"]):
        if seed not in excluded and (not spec["quad"] or any(map(quad, deal(seed).hands))):
            yield seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    if parser.parse_args().mode == "freeze":
        save(SPEC, plan())
        save(SPLIT, partition())
    else:
        verify()
        if partition()["splits"] != read():
            raise ValueError("Changed hands")
    print("Protocol", digest(SPEC), "exclusions", {k: len(s["exclude"]) for k, s in read().items()})
