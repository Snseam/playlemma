"""Build or check equilibrium certificates from the registered V8.1 play traces."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic, time

from projects.doudizhu.rules import cards
from research.doudizhu.equilibria import decode, encode
from research.doudizhu.net_cases import SOURCE, cases
from research.doudizhu.net_equilibrium import NetGame

HERE = Path(__file__).resolve().parent
LOG = HERE / "net_equilibria.jsonl"
REPORT = HERE / "net_results.json"


def certify(case, previous=None):
    seed, side, step, group, public = case
    game = NetGame(public)
    pool, locked = public.pool()
    entry = dict(seed=seed, side=side, step=step, group=group, turn=public.turn,
                 landlord=public.landlord, counts=list(public.counts), remaining=cards(pool),
                 reserved=cards(locked), worlds=game.worlds, physical_deals=game.physical,
                 decisions=list(map(len,game.decisions)), leaves=sum(game.outcomes.values()),
                 possible_net=sorted(game.outcomes))
    if previous is None:
        value, mixture, rounds = game.solve()
    else:
        value = Fraction(previous["landlord_net"])
        mixture = decode(previous)
        rounds = previous["rounds"]
    lo, hi = game.bounds(*mixture)
    if lo != value or value != hi or game.replay(public, mixture) != value:
        raise ArithmeticError(f"positive regret or wrong value at {seed}/{side}")
    entry.update(landlord_net=str(value), lower=str(lo), upper=str(hi),
                 strategies=encode(mixture), rounds=rounds)
    if previous is not None and previous != entry:
        raise ValueError("inconsistent public game")
    return entry


def summarize(rows):
    return dict(cases=len(rows), decisions_both_teams=sum(all(r["decisions"]) for r in rows),
                group_counts=Counter(r["group"] for r in rows),
                variable_multiplier=sum(len(set(map(abs,r["possible_net"])))>1 for r in rows),
                worlds=sum(r["worlds"] for r in rows),
                physical_deals=sum(r["physical_deals"] for r in rows),
                leaves=sum(r["leaves"] for r in rows),
                mixed=sum(any(len(team)>1 for team in r["strategies"]) for r in rows),
                solved=sum(r["lower"] == r["upper"] for r in rows),
                primary_sha256=sha256((SOURCE / "primary.json").read_bytes()).hexdigest())


def build(mode, stop=None, deadline=None):
    start = monotonic()
    rows = []
    stored = [] if mode == "write" else list(map(json.loads, LOG.read_bytes().splitlines()))
    for i, case in enumerate(cases()):
        if stop and (stop.exists() or time() >= deadline or os.getloadavg()[0] > 24):
            raise SystemExit("interrupted at resource boundary")
        rows.append(certify(case, stored[i] if mode == "check" else None))
    raw = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    report = dict(summarize(rows), archive_sha256=sha256(raw).hexdigest())
    elapsed = round(monotonic()-start,3)
    if mode == "write":
        if LOG.exists() or REPORT.exists():
            raise FileExistsError("archive already exists")
        with LOG.open("xb") as f:
            f.write(raw)
        with REPORT.open("x") as f:
            print(json.dumps(dict(report, seconds=elapsed), indent=2), file=f)
    else:
        expected = json.loads(REPORT.read_bytes())
        expected.pop("seconds")
        if raw != LOG.read_bytes() or report != expected:
            raise ValueError("changed evidence")
    print(json.dumps(dict(report, run_seconds=elapsed), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","write","solve"),default="check",nargs="?")
    parser.add_argument("--stop",type=Path)
    parser.add_argument("--deadline",type=int)
    args = parser.parse_args()
    if args.stop and not args.deadline:
        parser.error("--stop requires --deadline")
    signal.alarm(240)
    build(args.mode,args.stop,args.deadline)
