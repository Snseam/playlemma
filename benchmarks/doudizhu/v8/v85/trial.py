"""One development batch, changing only review on opposing responses."""
import gzip
import json
from pathlib import Path
import signal
import sys
from time import time
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, certified
from benchmarks.doudizhu.v8.v83 import trial as prev
from benchmarks.doudizhu.v8.v84 import trial as v84
from benchmarks.doudizhu.v8.v85 import policy
from projects.doudizhu.rules import deal

DIR = Path(__file__).resolve().parent
LOCK = DIR/"protocol.json"
FIRST, N, FULL, STRIDE = 89000001, 1024, 8, 128
END = 1798322550
REGRESSION = (88000286,88000441)


def guard(root, cap=None, monitor=True):
    if root is None:
        return
    gate = json.loads((root/"gate.json").read_bytes())
    limit = min(gate["max_job_seconds"],int(END-time()-110))
    if limit<=0 or gate["action"]!="run" or (root/"STOP").exists():
        raise SystemExit("dispatch closed")
    if cap:
        signal.alarm(min(limit,cap))
    if monitor:
        return prev.monitor()


def regression():
    # Replay only the first different seat up to the historical divergence.
    raw = gzip.decompress((v84.DIR/"games.jsonl.gz").read_bytes())
    checked = []
    for r in map(json.loads,raw.splitlines()):
        if r["seed"] not in REGRESSION:
            continue
        a,b = r["control"]
        old, new = certified.AuctionPolicy(), policy.AuctionPolicy()
        step = next(k for k,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y)
        prefix = a["bids"]+a["actions"][:step]
        g = deal(r["seed"])
        for i in prefix:
            g = g.step(i)
        seat = g.turn
        g = deal(r["seed"])
        for i in prefix:
            if g.turn==seat and (old.choose(g.actor())!=i or new.choose(g.actor())!=i):
                raise ArithmeticError("earlier regression mismatch")
            g = g.step(i)
        v = g.actor()
        if (policy.context(v)!="opponent" or old.choose(v)!=b["actions"][step]
                or new.choose(v)!=a["actions"][step] or old.reason!="win_advisor"):
            raise ArithmeticError("expected response not restored")
        checked.append(r["seed"])
    if tuple(checked)!=REGRESSION:
        raise ValueError("missing regression")
    return checked


def protocol():
    sources = [Path(p) for p in (__file__,policy.__file__,base.__file__,paired.__file__)]
    return dict(first=FIRST,deals=N,regression_only=list(REGRESSION),schedule="bid123",
                parent=v7_lock.digest(prev.LOCK),previous_dev=v7_lock.digest(v84.LOCK),
                sha256={p.name:v7_lock.digest(p) for p in sources},
                scope="Development. V8.5 suppresses only V8.3 win review when responding to "
                      "an opponent. Each vs original HyperDou-Net v1.0 on both assignments "
                      "of the same deal and same bid123. No tuning, pooling or extension.",
                method="Run all V8.3 games, log every advisor override. Independently run "
                       "V8.5 from the start if an opponent-response override occurred or in "
                       "the first full_pairs deals. Otherwise identical by induction. "
                       "Replay every game, re-infer both policies on sampled pairs starting "
                       "at first every stride and cross-check first differences.",
                full_pairs=FULL, stride=STRIDE,
                inference="Primary net difference: 95% lower limit >0. Report win delta. "
                          "Require win lower limit >=0 as well for a joint improvement. "
                          "Each vs original requires both lower limits >50% and >0. "
                          "Use per-deal means of both legs, 1.96 sample SE, draws half and zero. "
                          "Include unchanged deals. Leave out each whole deal in turn for "
                          "mean sensitivity. Report role, both-loss, bomb and spring components.",
                budget="Mac single process and numeric thread, nice 19, CI/load guards every "
                       "16 deals. At most 515 seconds and end 110 seconds before deadline.",
                deadline=END)


def verify():
    v84.verify()
    if json.loads(LOCK.read_bytes())!=protocol():
        raise ValueError("protocol drift")
    if FIRST<v84.FIRST+v84.N or any(FIRST<start+n for start,n in prev.SCHEDULE.values()):
        raise ValueError("overlapping development seeds")


def leg(seed,side,candidate):
    events = []
    parent = policy.AuctionPolicy if candidate else certified.AuctionPolicy

    class Observed(parent):
        def choose(self,v,cropped=False):
            i = super().choose(v,cropped)
            if self.reason=="win_advisor":
                events.append([len(v.history),v.seat,policy.context(v),i])
            return i

    with patch.object(base.play,"AuctionPolicy",Observed):
        g = base.leg(seed,side,"bid123")
    if g["changes"].get("win_advisor",0)!=len(events) or (candidate and trigger(events)):
        raise ArithmeticError("incorrect advisor trace")
    return dict(game=g,overrides=events)


def trigger(events):
    return next((e for e in events if e[2]=="opponent"),None)


def pair(seed):
    control, reruns = [], []
    for side in (0,1):
        old = leg(seed,side,False)
        control.append(old)
        event = trigger(old["overrides"])
        new = leg(seed,side,True) if event or seed<FIRST+FULL else None
        if new:
            a,b = old["game"],new["game"]
            first = next((j for j,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y),None)
            if (a["bids"]!=b["bids"] or (event and first!=event[0]-len(a["bids"]))
                    or (not event and a["actions"]!=b["actions"])):
                raise ArithmeticError("first difference not explained")
        reruns.append(new)
    return dict(seed=seed,control=control,reruns=reruns)


def run(root):
    out = root/"doudizhu"/"v85"
    out.mkdir(exist_ok=True)
    path = out/"games.jsonl"
    done = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    if [r["seed"] for r in done]!=list(range(FIRST,FIRST+len(done))) or len(done)>=N:
        raise ValueError("completed or invalid checkpoint")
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
    task, root = sys.argv[1],Path(sys.argv[2])
    guard(root,515 if task=="run" else 40)
    if task=="freeze":
        v84.verify()
        print("regressions",regression(),flush=True)
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print("protocol",v7_lock.digest(LOCK),flush=True)
    verify()
    if task=="run":
        run(root)
