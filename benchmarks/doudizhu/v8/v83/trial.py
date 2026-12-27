"""Independent V8.3 intervention test. Freeze the model, schedule and analysis before play."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
from time import time
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_local, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, ceiling_dev, ceiling_eval, certified, certified_audit, league
from engines.doudizhu import worlds
from projects.doudizhu.rules import deal
from research.doudizhu import trump_witness

DIR = Path(__file__).resolve().parent / "holdout"
LOCK = DIR / "protocol.json"
SCHEDULE = {"bid123": (87000001,1024), "fixed": (87010001,512)}
END = 1798318781  # 2026-12-26T20:59:41Z
FULL = 8


def protocol():
    inputs = [Path(p) for p in (certified.__file__,trump_witness.__file__,worlds.__file__,
                                  certified_audit.__file__,__file__)]
    return dict(strategy="V8.3 frozen certified vs V8.2, each vs original HyperDou-Net v1.0",
                source_sha256={p.name:v7_lock.digest(p) for p in inputs},
                parent=v7_lock.digest(ceiling_eval.LOCK),
                schedule={m:list(s) for m,s in SCHEDULE.items()},
                design="Two opposite assignments per deal. Shared bid123 first, then fixed one "
                       "only if at least 270 seconds remain before dispatch cutoff. "
                       "No extension, pooling or retuning. Old cases 86000670 and 86010752 excluded.",
                budget="Mac nice 19, one process, one numerical thread. Abort on CI or load>24. "
                       "At most 600 seconds per job, latest gate cap, stop 105 s before cutoff.",
                deadline=END, full_pairs_from_start=FULL,
                method="V8.2 full inference. Reconstruct every candidate public View. "
                       "Repeat V8.3 from scratch on every certified game and first eight pairs. "
                       "All other paths are identical by induction. Retain all certificate witnesses.",
                criterion="Primary: positive win and nonnegative team net change, both lower "
                          "95% limits respectively >0 and >=0. Normal 1.96 SE on whole-deal "
                          "means of both legs, draws half wins and zero net. Zero events or zero "
                          "sample variance do not demonstrate equivalence. Report flips and cost. "
                          "Separately evaluate each vs HyperDou with previous 50% and 0 gates.")


def verify():
    league.verify()
    if (base.protocol()!=json.loads((base.DIR/"protocol.json").read_bytes())
            or ceiling_eval.protocol()!=json.loads(ceiling_eval.LOCK.read_bytes())
            or protocol()!=json.loads(LOCK.read_bytes())):
        raise ValueError("inputs differ from registered versions")


def inspect(seed,side,g):
    state = deal(seed)
    for i in g["bids"]:
        state = state.step(i)
    for step,i in enumerate(g["actions"]):
        if int(state.turn != state.landlord) == side and state.target is None:
            v = state.actor()
            j = certified.guard(v)
            if j is not None:
                proof = certified_audit.prove(v)
                if not proof["witnesses"] or v.actions[j].cards != v.hand:
                    raise ArithmeticError("unverified finish")
                return dict(step=step,old=i,new=j,proof=proof)
        state = state.step(i)


def pair(mode, seed):
    with ceiling_dev.candidate():
        original = [base.leg(seed,side,mode) for side in (0,1)]
    events, fresh = [], []
    for side,old in enumerate(original):
        trigger = inspect(seed,side,old)
        events.append(trigger)
        if trigger is not None or seed-SCHEDULE[mode][0] < FULL:
            with patch.object(base.guarded,"Policy",certified.Policy), patch.object(
                    base.play,"AuctionPolicy",certified.AuctionPolicy):
                new = base.leg(seed,side,mode)
            expected = old["actions"] if trigger is None else old["actions"][:trigger["step"]]+[trigger["new"]]
            if (new["actions"]!=expected or new["bids"]!=old["bids"] or
                    (new["actions"]==old["actions"] and new["scores"]!=old["scores"])):
                raise ArithmeticError("V8.3 model replay differs")
            fresh.append(new)
        else:
            fresh.append(None)
    return dict(seed=seed,mode=mode,control=original,events=events,reruns=fresh)


def permit(root):
    gate=json.loads((root/"gate.json").read_bytes())
    if (root/"STOP").exists() or gate["action"]!="run" or time()>=END-105:
        raise SystemExit("gate closed")
    return int(gate["max_job_seconds"])


def monitor():
    row=v7_local.snapshot()
    processes=subprocess.check_output(["ps","-axo","comm="],text=True,timeout=4)
    workers=("runner.worker","gitlab-runner","buildkite-agent","jenkins","agent.worker")
    row["ci"]=sum(any(token in p.lower() for token in workers) for p in processes.splitlines())
    if row["ci"] or row["load"]>24 or row["rss_peak_mib"]>1000 or row["priority"]!=19:
        raise SystemExit("host busy")
    return row


def run(mode,root):
    limit=min(600,permit(root),int(END-105-time()))
    if limit<1:
        raise SystemExit("deadline")
    signal.alarm(limit)
    os.setpriority(os.PRIO_PROCESS,0,19)
    monitor()
    out=root/"doudizhu"/"v83hold"
    out.mkdir(exist_ok=True)
    path=out/(mode+".jsonl")
    start,count=SCHEDULE[mode]
    done=list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    if len(done)>=count or [r["seed"] for r in done]!=list(range(start,start+len(done))):
        raise ValueError("already done or bad checkpoint")
    if mode=="fixed" and not done:
        if time()>END-270 or len((out/"bid123.jsonl").read_bytes().splitlines())!=SCHEDULE["bid123"][1]:
            raise SystemExit("secondary stage not available")
    with path.open("a",buffering=1) as stream, (out/(mode+".monitor")).open("a",buffering=1) as log:
        for i in range(len(done),count):
            permit(root)
            if i%16==0 or i==len(done):
                print(json.dumps(monitor()),file=log)
            record=pair(mode,start+i)
            print(json.dumps(record,separators=(",",":"),ensure_ascii=False),file=stream)
            if (i+1)%128==0:
                print(mode,i+1,flush=True)
        print(json.dumps(monitor()),file=log)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["freeze","run","verify"])
    p.add_argument("mode",choices=SCHEDULE,nargs="?")
    p.add_argument("--root",type=Path)
    args=p.parse_args()
    if args.task=="freeze":
        permit(args.root)
        DIR.mkdir()
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print("protocol",sha256(LOCK.read_bytes()).hexdigest(),flush=True)
    verify()
    if args.task=="run":
        run(args.mode,args.root)
