"""Fresh, disjoint tests for production V4.1 and offline V6. Never change V4/V5 archives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.doudizhu import challenge, douzero, paired, rerank, residual
from engines.doudizhu import endplay, player, worlds
from projects.doudizhu.rules import TRUMPS, deal, settle

HERE = Path(__file__).resolve().parent
LOCK = HERE / "followup_protocol.json"
LOG = HERE / "followup.jsonl"
REPORT = HERE / "followup.json"
SERIES = (
    ("v4.1", "v2", True, 71000001, 192),
    ("v4.1", "RLCard", False, 72000001, 192),
    ("v6", "ADP", False, 73000001, 768),
    ("v6", "WP", False, 74000001, 768),
    ("v6", "ResNet", False, 75000001, 384),
)


def protocol():
    original = paired.manifest()
    if paired.dumps(original) != paired.LOCK.read_text():
        raise ValueError("upstream protocol changed")
    inputs = [Path(__file__), Path(paired.__file__), Path(endplay.__file__), Path(worlds.__file__),
              Path(residual.__file__), Path(rerank.__file__), paired.LOCK]
    return {"series_candidate_opponent_auction_seed_count": SERIES,
            "development": [68000001, 68000064], "rules": original["rules"],
            "hypothesis": original["hypothesis"], "ci": original["ci"],
            "auction": original["auction"], "metrics": original["metrics"], "cost": original["cost"],
            "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}}


def select(v, name, rng):
    if name == "v6":
        return rerank.choose(v)
    if name == "v4.1":
        return endplay.choose(v)
    if name == "ResNet":
        if len(v.actions) == 1:
            return 0
        return int(residual.forward(*residual.observation(v, range(len(v.actions)))).argmax())
    return challenge.select(v, name, rng)


def match(seed, profiles, auction, old=None, rerun=False):
    g = deal(seed)
    while g.turn is not None and g.landlord is None:
        g = g.step(player.choose(g.actor(), "v2") if auction else int(g.turn == seed % 3))
    rng = np.random.RandomState(610041) if "RLCard" in profiles else None
    trace, calls, times = [], [0, 0], [0, 0]
    while g.turn is not None:
        v = g.actor()
        side = int(g.turn != g.landlord)
        if old is None or rerun:
            t = perf_counter_ns()
            i = select(v, profiles[side], rng)
            times[side] += perf_counter_ns() - t
        else:
            i = old["actions"][len(trace)]
        g = g.step(i)
        calls[side] += 1
        trace.append(i)
    result = dict(landlord=g.landlord, actions=trace, scores=settle(g)["scores"],
                  bombs=sum(m.kind in TRUMPS for _, m in g.history), turns=calls,
                  time_ns=old["time_ns"] if old else times)
    if old is not None and result != old:
        raise ValueError((seed, profiles))
    return result


def run(save, rerun):
    if LOCK.read_text() != paired.dumps(protocol()):
        raise ValueError("frozen inputs changed")
    if save and (LOG.exists() or REPORT.exists()):
        raise FileExistsError("refusing to replace the frozen sample")
    if save or rerun:
        for role in douzero.ROLES:
            for group in ("ADP", "WP"):
                douzero.load(group, role)
            residual.load(role)
    old = iter(()) if save else iter(LOG.read_text().splitlines())
    rows, reports = [], []
    for a, b, auction, first, count in SERIES:
        group = []
        for seed in range(first, first + count):
            previous = None if save else json.loads(next(old))
            pair = [match(seed, profiles, auction, previous["pair"][i] if previous else None, rerun)
                    for i, profiles in enumerate(((a, b), (b, a)))]
            row = dict(candidate=a, rival=b, seed=seed, pair=pair)
            group.append(pair)
            rows.append(json.dumps(row, separators=(",", ":")) + "\n")
        stats = dict(candidate=a, rival=b, auction=auction, **paired.summary(group))
        print(stats, flush=True)
        reports.append(stats)
    log = "".join(rows)
    report = paired.dumps(dict(sha256=sha256(log.encode()).hexdigest(), results=reports))
    if save:
        LOG.write_text(log)
        REPORT.write_text(report)
    elif log != LOG.read_text() or report != REPORT.read_text():
        raise ValueError("different log or aggregate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    for option in ("freeze", "run", "check", "rerun"):
        cmd.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
    else:
        run(args.run, args.rerun)
