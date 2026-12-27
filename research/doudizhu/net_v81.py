"""Measure the V8.1 best-response gap from its local observations, including its memory."""
import argparse
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic, time

from projects.doudizhu.rules import View, legal
from research.doudizhu.net_archive import HERE, LOG
from research.doudizhu.net_cases import cases
from research.doudizhu.net_equilibrium import NetGame

PLANS = HERE / "net_v81.jsonl"
REPORT = HERE / "net_v81_results.json"


def previous(v):
    """Recover the same seat's preceding observation from only its current local data."""
    for i in range(len(v.history)-1, -1, -1):
        seat, move = v.history[i]
        if move.kind == "bid":
            break
        if seat == v.seat:
            hand = tuple(sorted(v.hand + move.cards))
            counts = list(v.counts)
            for s, m in v.history[i:]:
                counts[s] += len(m.cards)
            target = leader = None
            for s, m in reversed(v.history[max(0,i-2):i]):
                if m.cards:
                    leader, target = s, m
                    break
            actions = legal(hand, target)
            return View(seat, hand, tuple(counts), v.landlord, v.bottom, v.bid, v.history[:i],
                        target, leader, actions), actions.index(move)
    return None


@lru_cache(maxsize=24)
def before(v):
    from benchmarks.doudizhu.v8.guarded import Guarded
    prior = previous(v)
    if prior is None:
        actor = Guarded()
        actor.review = None
    else:
        last, i = prior
        actor = deepcopy(before(last))
        # A recorded action fixes all its tokens. Replay need not infer the
        # action that this policy would have chosen in the earlier game.
        actor.choose(last, (i,))
    return actor


def decide(view):
    from benchmarks.doudizhu.v7 import lines
    from benchmarks.doudizhu.v8.guarded import Policy
    allowed, _ = lines(view)
    if allowed and len(allowed) == 1:
        return allowed[0]
    policy = Policy()
    policy.actor = deepcopy(before(view))
    return policy.choose(view)


def evaluate(case, certificate, stored=None):
    seed, side, step, _, public = case
    if (seed,side,step) != tuple(certificate[k] for k in ("seed","side","step")):
        raise ValueError("mismatched public case")
    game = NetGame(public)
    if stored is None:
        plans = [[decide(v) for v in team] for team in game.decisions]
    else:
        plans = stored["plans"]
    pure = tuple({tuple(a): Fraction(1)} for a in plans)
    lo, hi = game.bounds(*pure)
    actual = game.replay(public,pure)
    value = Fraction(certificate["landlord_net"])
    if not lo <= value <= hi or not lo <= actual <= hi:
        raise ArithmeticError("inconsistent best responses")
    return dict(seed=seed,side=side,step=step,plans=plans,lower=str(lo),upper=str(hi),
                gap=str(hi-lo),equilibrium_net=str(value),self_play_net=str(actual),
                landlord_deviation=str(hi-actual),farmer_deviation=str(actual-lo))


def main(mode, stop, deadline):
    start = monotonic()
    if mode != "check":
        from benchmarks.doudizhu.v8 import league
        league.verify()
    stored = [] if mode=="write" else list(map(json.loads, PLANS.read_bytes().splitlines()))
    original = LOG.read_bytes()
    rows = []
    for case, cert in zip(cases(),map(json.loads,original.splitlines()),strict=True):
        if stop and (stop.exists() or time()>=deadline or os.getloadavg()[0]>24):
            raise SystemExit("resource limit")
        record = evaluate(case,cert,stored[len(rows)] if mode=="check" else None)
        before.cache_clear()
        rows.append(record)
        if mode != "check":
            print(record["seed"],record["side"],record["gap"],flush=True)
    raw = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    gaps = list(map(Fraction, (r["gap"] for r in rows)))
    report = dict(cases=len(gaps), positive=sum(g>0 for g in gaps), mean_gap=str(sum(gaps)/len(gaps)),
                  worst_gap=str(max(gaps)), local_choices=sum(sum(map(len,r["plans"])) for r in rows),
                  certificates_sha256=sha256(original).hexdigest(), plans_sha256=sha256(raw).hexdigest())
    elapsed = round(monotonic()-start,3)
    if mode == "write":
        if PLANS.exists() or REPORT.exists():
            raise FileExistsError("already archived")
        with PLANS.open("xb") as f:
            f.write(raw)
        with REPORT.open("x") as f:
            print(json.dumps(dict(report,seconds=elapsed),indent=2),file=f)
    else:
        expected = json.loads(REPORT.read_bytes())
        expected.pop("seconds")
        if raw != PLANS.read_bytes() or expected != report:
            raise ValueError("different choices or values")
    print(json.dumps(dict(report,run_seconds=elapsed),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("write","check","rerun"),default="check",nargs="?")
    parser.add_argument("--stop",type=Path)
    parser.add_argument("--deadline",type=int)
    args = parser.parse_args()
    if args.stop and not args.deadline:
        parser.error("--stop requires --deadline")
    signal.alarm(600)
    main(args.mode,args.stop,args.deadline)
