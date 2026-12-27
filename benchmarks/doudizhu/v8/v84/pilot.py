"""Regression only. Compare whole witness sets, including counterexamples and negatives."""
from collections import Counter
import gzip
import json
from pathlib import Path
import signal
import sys
from time import time

from benchmarks.doudizhu.v8 import ceiling_eval
from benchmarks.doudizhu.v8.v83 import trial
from benchmarks.doudizhu.v8.v84 import search
from projects.doudizhu.rules import deal
from research.doudizhu.trump_witness import evidence, verify, worlds

END=1798319711


def protect(root,cap):
    gate=json.loads((root/"gate.json").read_bytes())
    seconds=min(cap,gate["max_job_seconds"],int(END-time()-80))
    if (root/"STOP").exists() or gate["action"]!="run" or seconds<=0:
        raise SystemExit("closed")
    signal.alarm(seconds)
    trial.monitor()


def fixtures():
    for mode,seed,step in (("bid123",86010752,43),("fixed",86000670,31)):
        raw=gzip.decompress((ceiling_eval.DIR/(mode+".jsonl.gz")).read_bytes())
        r=next(r for r in map(json.loads,raw.splitlines()) if r["seed"]==seed)
        g=r["pair"][1]
        state=deal(seed)
        for i in g["bids"]+g["actions"][:step]:
            state=state.step(i)
        yield state.actor()
    for mode in ("bid123","fixed"):
        raw=gzip.decompress((trial.DIR/(mode+".jsonl.gz")).read_bytes())
        found=0
        for r in map(json.loads,raw.splitlines()):
            for side,g in enumerate(r["control"]):
                state=deal(r["seed"])
                for i in g["bids"]:
                    state=state.step(i)
                for i in g["actions"]:
                    if state.target is None and int(state.turn!=state.landlord)==side:
                        v=state.actor()
                        if (len(v.actions)>1 and sum(v.counts)-len(v.hand)<=12
                                and any(m.cards==v.hand for m in v.actions)):
                            yield v
                            found+=1
                    state=state.step(i)
            if found>=40:
                break


def check():
    counts=Counter()
    for v in fixtures():
        reference={(st.hands,w) for w,st,_ in evidence(v)}
        actual={(st.hands,w) for w,st in search.constructs(v)}
        if actual!=reference:
            raise ArithmeticError("different feasible witness set")
        states,_=worlds(v)
        for st in states.values():
            if st.actor()!=v:
                raise ArithmeticError("private split leaked")
        for st in (next(iter(states.values())),next(reversed(states.values()))):
            if {(s.hands,w) for w,s in search.constructs(st.actor())}!=actual:
                raise ArithmeticError("decision depends on true allocation")
        for w,st in search.constructs(v):
            verify(st,w)
        counts["observations"]+=1
        counts["positive"]+=bool(reference)
        counts["witnesses"]+=len(actual)
        counts["allocations"]+=len(states)
    if counts["positive"]<2 or counts["observations"]<20:
        raise ValueError("insufficient regression coverage")
    return dict(counts,differences=0)


if __name__=="__main__":
    if len(sys.argv)>1:
        protect(Path(sys.argv[1]),65)
    print(json.dumps(check(),indent=2))
