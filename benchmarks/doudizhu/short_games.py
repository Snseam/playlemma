"""Frozen independent public endgames. Evaluate exact unilateral deviation gains, not match rates."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from benchmarks.doudizhu import followup, paired
from engines.doudizhu import player
from projects.doudizhu.rules import deal
from research.doudizhu import coalition, equilibria, minimax, strategy

HERE = Path(__file__).resolve().parent
LOCK = HERE / "short_protocol.json"
LOG = HERE / "short_games.jsonl"
REPORT = HERE / "short_games.json"
START, COUNT = 76000001, 1024
OPPONENTS = ("v4.1", "v6", "ADP", "WP", "ResNet")


def protocol():
    if followup.LOCK.read_text() != paired.dumps(followup.protocol()):
        raise ValueError("upstream input changed")
    sources = [Path(x.__file__) for x in (coalition, equilibria, minimax, strategy)]
    return {
        "start": START, "count": COUNT, "opponents": OPPONENTS,
        "prefix": "First 5/6 cards, both teams have choices after forced finishes. Seat 0 V2 vs Guard.",
        "prior": "Reserve remaining known bottom, then allocate remaining physical cards uniformly.",
        "objective": "Landlord WP. Farmer pair pre-agrees plan, no sharing hands. All take immediate wins.",
        "metric": "Upper minus lower (sum of unilateral gains). Exact arithmetic, equal prefix weights.",
        "coverage": "Archive over-budget cases, exclude only those from all comparisons. No deal replacement.",
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                   for p in [Path(__file__), followup.LOCK, *sources]},
    }


def prefixes():
    for seed in range(START, START + COUNT):
        s = deal(seed)
        while s.turn is not None:
            v = s.actor()
            if sum(v.counts) in (5, 6):
                public = coalition.Public.observe(v)
                g = coalition.Game(public)
                if all(g.decisions):
                    yield seed, public, g
                    break
            s = s.step(player.choose(v, "v2" if v.seat == 0 else "guard"))


def audit(seed, public, game, old, rerun):
    result = dict(seed=seed, step=len(public.history), counts=list(public.counts),
                  worlds=game.worlds, mass=game.mass)
    try:
        before = perf_counter_ns()
        if old and not rerun and "strategies" in old:
            value, mixture = Fraction(old["value"]), equilibria.decode(old)
        else:
            value, mixture, _ = game.solve()
        elapsed = perf_counter_ns() - before
        if game.bounds(*mixture) != (value, value):
            raise ArithmeticError("positive deviation gain")
        for team, dist in zip(game.decisions, mixture):
            for plan in dist:
                if tuple(strategy.local_action(v, team, plan) for v in team) != plan:
                    raise ArithmeticError("execution differs from the certificate")
        rivals = {}
        for name in OPPONENTS:
            if old and not rerun and "rivals" in old:
                plans = old["rivals"][name]["actions"]
            else:
                plans = [[followup.select(v, name, None) for v in team] for team in game.decisions]
            lo, hi = game.bounds(*({tuple(plan): Fraction(1)} for plan in plans))
            if not lo <= value <= hi:
                raise ArithmeticError("rival bounds exclude equilibrium")
            rivals[name] = dict(actions=plans, lower=str(lo), upper=str(hi), gap=str(hi - lo))
        result.update(value=str(value), strategies=equilibria.encode(mixture), rivals=rivals,
                      solve_ns=old["solve_ns"] if old else elapsed)
    except OverflowError as exc:
        result["unresolved"] = str(exc)
    if old and old != result:
        raise ValueError(f"changed endgame {seed}")
    return result


def summarize(rows):
    valid = [r for r in rows if "value" in r]
    metrics = {}
    for name in OPPONENTS:
        gaps = [Fraction(r["rivals"][name]["gap"]) for r in valid]
        mean = sum(gaps) / len(valid)
        metrics[name] = dict(mean_gap=str(mean), mean_percentage_points=round(100 * float(mean), 6),
                             positive=sum(g > 0 for g in gaps), worst=str(max(gaps)))
    return dict(deals=COUNT, qualifying=len(rows), solved=len(valid),
                unresolved=[r["seed"] for r in rows if "unresolved" in r],
                worlds=sum(r["worlds"] for r in valid), mass=sum(r["mass"] for r in valid),
                solved_gap="0", mean_solve_ms=round(sum(r["solve_ns"] for r in valid) / len(valid) / 1e6, 3),
                max_solve_ms=round(max(r["solve_ns"] for r in valid) / 1e6, 3), rivals=metrics)


def run(save, rerun):
    if LOCK.read_text() != paired.dumps(protocol()):
        raise ValueError("frozen input changed")
    if save and (LOG.exists() or REPORT.exists()):
        raise FileExistsError("refusing to overwrite the archive")
    old = [] if save else list(map(json.loads, LOG.read_text().splitlines()))
    rows = [audit(seed, public, game, None if save else old[i], rerun)
            for i, (seed, public, game) in enumerate(prefixes())]
    log = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    report = paired.dumps(dict(sha256=sha256(log.encode()).hexdigest(), **summarize(rows)))
    if save:
        LOG.write_text(log)
        REPORT.write_text(report)
    elif log != LOG.read_text() or report != REPORT.read_text():
        raise ValueError("different report")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for arg in ("freeze", "run", "check", "rerun"):
        group.add_argument("--" + arg, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
    else:
        run(args.run, args.rerun)
