"""Compare the singleton-side theorem with full matrix solving on real public histories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic, time

from projects.doudizhu.rules import deal
from research.doudizhu.coalition import Public
from research.doudizhu.equilibria import encode
from research.doudizhu.four_cards import eligible, solve
from research.doudizhu.net_cases import cases, traces
from research.doudizhu.net_equilibrium import NetGame

LOG = Path(__file__).with_name("four.jsonl")
REPORT = LOG.with_suffix(".json")


def starts():
    for seed, side, actions in traces():
        state = deal(seed)
        while state.landlord is None:
            state = state.step(int(state.turn==seed%3))
        for step, i in enumerate(actions):
            if sum(map(len,state.hands)) <= 4:
                yield seed, side, step, Public.observe(state.actor())
                break
            state = state.step(i)
    for seed, side, step, _, public in cases():
        if eligible(public):
            yield seed, side, step, public


def compare(public):
    game = NetGame(public)
    value, plans = solve(public,game)
    reference = game.solve()[0]
    if (value != reference or game.bounds(*plans) != (value,value)
            or game.replay(public,plans) != value):
        raise ArithmeticError("dominance, unrestricted deviations and full game disagree")
    return dict(counts=list(public.counts),landlord=public.landlord,turn=public.turn,
                worlds=game.worlds,physical=game.physical,decisions=list(map(len,game.decisions)),
                value=str(value),strategies=encode(plans))


def audit(write=False,stop=None,deadline=None):
    started = monotonic()
    rows = []
    for seed,side,step,public in starts():
        if stop and (stop.exists() or time()>=deadline or os.getloadavg()[0]>24):
            raise SystemExit("interrupted by host limits")
        rows.append(dict(seed=seed,side=side,step=step,**compare(public)))
    raw = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    report = dict(cases=len(rows), worlds=sum(r["worlds"] for r in rows),
                  physical=sum(r["physical"] for r in rows), both_choose=sum(all(r["decisions"]) for r in rows),
                  cards=Counter(str(sum(r["counts"])) for r in rows),
                  landlord_single=sum(r["counts"][r["landlord"]]==1 for r in rows),
                  sha256=sha256(raw).hexdigest(), mismatches=0)
    elapsed = round(monotonic()-started,3)
    if write:
        if LOG.exists() or REPORT.exists():
            raise FileExistsError("results already archived")
        with LOG.open("xb") as f:
            f.write(raw)
        with REPORT.open("x") as f:
            print(json.dumps(dict(report,seconds=elapsed),indent=2),file=f)
    else:
        old = json.loads(REPORT.read_bytes())
        old.pop("seconds")
        if raw != LOG.read_bytes() or report != old:
            raise ValueError("changed evidence")
    print(json.dumps(dict(report,run_seconds=elapsed),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--stop",type=Path)
    parser.add_argument("--deadline",type=int)
    args = parser.parse_args()
    signal.alarm(180)
    audit(args.write,args.stop,args.deadline)
