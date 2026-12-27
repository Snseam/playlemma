"""V8.6 single-condition development batch. Full control and exact intervention replay."""
import json
from pathlib import Path
import signal
import sys
from time import time
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, certified
from benchmarks.doudizhu.v8.v85 import trial as prior
from benchmarks.doudizhu.v8.v86 import policy

DIR = Path(__file__).resolve().parent
LOCK = DIR/"protocol.json"
FIRST, N, FULL, STRIDE = 90000001, 1024, 8, 128
END = 1798323899


def guard(root,cap=None,monitor=True):
    if root is None:
        return
    gate = json.loads((root/"gate.json").read_bytes())
    limit = min(gate["max_job_seconds"],int(END-time()-100))
    if limit<=0 or gate["action"]!="run" or (root/"STOP").exists():
        raise SystemExit("closed")
    if cap:
        signal.alarm(min(limit,cap))
    if monitor:
        return prior.prev.monitor()


def protocol():
    sources = [Path(p) for p in (__file__,policy.__file__,base.__file__,paired.__file__)]
    return dict(first=FIRST,deals=N,full_pairs=FULL,stride=STRIDE,deadline=END,
                parent=v7_lock.digest(prior.LOCK),sha256={p.name:v7_lock.digest(p) for p in sources},
                design="V8.6 vs V8.3, each vs original HyperDou-Net v1.0, shared bid123 and "
                       "two team assignments per deal. Only skip the win advisor when responding "
                       "to the opponent with four of one rank or both jokers still held. "
                       "Keep V8.3 on leads, partner replies and all tactical overrides. "
                       "Fresh development deals only. No tuning, pooling or extension.",
                replay="Full V8.3 plus full V8.6 on all exposed games and first full_pairs. "
                       "Unaffected histories identical by induction. Replay all, independently "
                       "re-infer first and every stride-th pair thereafter and verify first changes, "
                       "including a different legal hidden split where possible.",
                measures="Primary net difference lower 95% limit >0. Joint improvement also needs "
                         "win credit difference lower limit >=0. Compare each to original with "
                         "lower limits >50% and >0. Average both legs then use 1.96 sample SE. "
                         "Draws half wins and zero points. All deals including no change. Report "
                         "leave-one mean range, roles, double wins/losses, bombs and springs, "
                         "eligible calls, actual overrides and breaks at first change. "
                         "A break uses cards from an intact bomb/rocket in a non-trump play.",
                budget="Mac single process and numeric thread, nice 19. Check CI and load every "
                       "16 deals. Cap 510s or gate cap or deadline minus 100s, whichever is first.")


def verify():
    prior.verify()
    if json.loads(LOCK.read_bytes())!=protocol() or FIRST<prior.FIRST+prior.N:
        raise ValueError("changed protocol or overlapping seeds")


def leg(seed,side,candidate):
    events,eligible = [],[]
    parent = policy.AuctionPolicy if candidate else certified.AuctionPolicy
    class Observed(parent):
        def choose(self,v,cropped=False):
            i = super().choose(v,cropped)
            if self.reason=="win_advisor":
                events.append([len(v.history),v.seat,policy.broad.context(v),i])
            if self.reason in ("network","win_advisor") and policy.window(v):
                eligible.append(len(v.history))
            return i

    with patch.object(base.play,"AuctionPolicy",Observed):
        g = base.leg(seed,side,"bid123")
    record = dict(game=g,overrides=events,eligible=eligible)
    if len(events)!=g["changes"].get("win_advisor",0) or (candidate and trigger(record)):
        raise ArithmeticError("invalid scope")
    return record


def trigger(record):
    return next((e for e in record["overrides"] if e[0] in record["eligible"]),None)


def pair(seed):
    old,reruns = [],[]
    for side in (0,1):
        a = leg(seed,side,False)
        event = trigger(a)
        b = leg(seed,side,True) if event or seed<FIRST+FULL else None
        if b:
            g,h = a["game"],b["game"]
            first = next((j for j,(x,y) in enumerate(zip(g["actions"],h["actions"])) if x!=y),None)
            if (g["bids"]!=h["bids"] or (event and first!=event[0]-len(g["bids"]))
                    or (not event and g["actions"]!=h["actions"])):
                raise ArithmeticError("unexplained divergence")
        old.append(a)
        reruns.append(b)
    return dict(seed=seed,control=old,reruns=reruns)


def run(root):
    out = root/"doudizhu"/"v86"
    out.mkdir(exist_ok=True)
    path = out/"games.jsonl"
    done = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    if [r["seed"] for r in done]!=list(range(FIRST,FIRST+len(done))) or len(done)>=N:
        raise ValueError("completed or invalid prefix")
    with path.open("a",buffering=1) as f, (out/"monitor.jsonl").open("a",buffering=1) as log:
        for i in range(len(done),N):
            sample = guard(root,monitor=i%16==0 or i==len(done))
            if sample:
                print(json.dumps(sample),file=log)
            print(json.dumps(pair(FIRST+i),separators=(",",":")),file=f)
            if (i+1)%128==0:
                print(i+1,flush=True)
        print(json.dumps(guard(root)),file=log)


if __name__=="__main__":
    cmd,root = sys.argv[1],Path(sys.argv[2])
    guard(root,510 if cmd=="run" else 35)
    if cmd=="freeze":
        prior.verify()
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print(v7_lock.digest(LOCK),flush=True)
    verify()
    if cmd=="run":
        run(root)
