"""Verify all saved games and experiment definitions, recompute diagnostic tables."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
import unittest

from .arena import Player, save
from .audit import _read, _require, _same, audit
from .endings import evaluate
from .metrics import describe, summary
from .publish import RUNS, view_game


def check_plans(base):
    runs = base / "experiments"
    for filename in ("freeze.json", "league-plan.json", "replication-plan.json"):
        plan = _read(runs / filename)
        for mod, digest in plan["frozen"].items():
            _require(sha256((base / "pp45" / f"{mod}.py").read_bytes()).hexdigest() == digest,
                     "Strategy file changed: " + mod)
        for name, spec in plan["tests"].items():
            config = _read(runs / name / "config.json")
            for key, expected in spec.items():
                expected = [str(Player.parse(p)) for p in expected] if key == "players" else expected
                _require(config[key] == expected, f"{name} configuration changed: {key}")


def sensitivity(games, player):
    skip = {g["seed"] for g in games if any(len(h) == 15 for h in g["left"])}
    scores = [g["scores"][g["players"].index(player)] for g in games if g["seed"] not in skip]
    return dict(removed_pairs=len(skip), games=len(scores), net=sum(scores),
                mean=round(sum(scores) / len(scores), 4) if scores else None)


def diagnostics(folder):
    config = _read(folder / "config.json")
    games = _read(folder / "games.json")
    compare = {}
    for a,b in combinations(config["players"], 2):
        pair = [r for r in games if a in r["players"] and b in r["players"]]
        compare[f"{a} vs {b}"] = dict(**describe(pair, a), no_shutout_pairs=sensitivity(pair, a))
    rates = defaultdict(Counter)
    for record in games:
        game = view_game(folder, record)
        for step in game["steps"]:
            cells = step["cells"]
            if len(cells[0]) == 4:
                gap = max(float(c[3]) for c in cells) - float(cells[step["a"]][3])
                rates[game["players"][step["p"]]].update(scored=1, top_including_ties=(gap == 0))
    return dict(matchups=compare, follow_estimates=dict(rates))


def verify(base, fast=False):
    check_plans(base)
    totals = Counter()
    result, threads, seeds = {}, set(), set()
    for name in RUNS:
        folder = base / "experiments" / name
        evidence = audit(folder, fast=fast)
        totals.update(evidence)
        _require(_same(summary(folder), _read(folder / "summary.json")), name + " summary mismatch")
        data = diagnostics(folder)
        data["replay"] = evidence
        result[name] = data
        used = {g["seed"] for g in _read(folder / "games.json")}
        _require(not (seeds & used), name + " reuses a deal seed")
        seeds |= used
        print(name, evidence, flush=True)
    for name in (*RUNS, "endings"):
        for file in (base / "experiments" / name / "calls").glob("*.json"):
            session = _read(file)["thread"]
            _require(session not in threads, "Shared model thread")
            threads.add(session)
    endings = evaluate(base / "experiments" / "endings")
    holdout = next(iter(result["holdout"]["matchups"].values()))
    transfer = next(iter(result["transfer"]["matchups"].values()))
    replica = next(iter(result["replication"]["matchups"].values()))
    return dict(runs=result, totals=dict(totals), model_threads_including_endings=len(threads),
                endings=endings, main_pass=holdout["mean"] > 0 and holdout["min_leave_one_out"] > 0
                and holdout["pair_wdl"][0] > holdout["pair_wdl"][2],
                transfer_positive=transfer["mean"] > 0,
                replication_positive_interval=replica["ci95"][0] > 0)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true", help="Skip regenerating match calculations")
    ap.add_argument("--write", action="store_true", help="Write verified results instead of comparing")
    args = ap.parse_args()
    if args.write and args.fast:
        ap.error("Only a full replay may produce the report")
    base = Path(__file__).resolve().parent.parent
    suite = unittest.defaultTestLoader.discover(str(base / "tests"))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        sys.exit(1)
    report = verify(base, args.fast)
    path = base / "reports" / "checks.json"
    if args.write:
        save(path, report)
    _require(_same(report, _read(path)), "Verification results differ from the report")
    print("OK", "fast" if args.fast else "full", report["totals"])
    for field in ("main_pass", "transfer_positive", "replication_positive_interval"):
        print(field, report[field])


if __name__ == "__main__":
    main()
