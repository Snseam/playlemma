"""Strict public-view estimators, each stopped at the next complete paired block."""
from pathlib import Path
from itertools import permutations
from statistics import median, mean
from time import perf_counter_ns, thread_time_ns
from random import Random
import ctypes as C
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round10"))
from timing10 import (View,State,DECK,remove,show,validate,need,init,deep,Paired,save,read,
                      check,end_at,monotonic,process_time,digest,deal,one,slow,continuation,world,pilot_rows)
need(digest(HERE.parent/"round10/timing10.py")=="347eb9fc7f087be5738262591e17962205cb4b16026e721d7d52119e7a64d396","kernel")
MODES=("base","mix","repeat")
ORDERS=list(permutations(MODES))
BLOCK={"base":4,"mix":1,"repeat":4}
DOMAIN={"base":"shared","mix":"shared","repeat":"repeat"}


def stream(v,domain):
    validate(v)
    rng=Random("r11.pp45/"+domain+"/"+show(v.hand))
    stock=remove(DECK,v.hand)
    while True:
        yield tuple(sorted(rng.sample(stock,15)))


def reset(p):
    blank=(C.c_float*len(p.params))()
    need(p.roller.lib.fast11_init(blank,len(blank)),"flush")
    init(p)


def block(v,ids,p,m,rng):
    if m=="mix":
        s=world(v,next(rng))
        return [[one(s,i,p) for i in ids]]
    n=BLOCK[m]
    result=p.roller.evaluate(v,ids,[next(rng) for _ in range(n)])
    need(all(s in (-1,1) for _,sign in result for s in sign),"terminal")
    return [[[net[j],int(sign[j]>0)] for net,sign in result] for j in range(n)]


def run_arm(v,ids,p,m,budget_ns,end,group):
    validate(v)
    need(len(ids)==len(set(ids))==2 and all(type(i)==int and 0<=i<len(v.actions) for i in ids),"candidates")
    check(end)
    reset(p)
    c=thread_time_ns()
    t=perf_counter_ns()
    rng=stream(v,group+"/"+DOMAIN[m])
    trace=[]
    total=0
    blocks=0
    while perf_counter_ns()-t<budget_ns:
        pair=block(v,ids,p,m,rng)
        trace.extend(pair)
        total+=sum(b[0]-a[0] for a,b in pair)
        blocks+=1
        if blocks%16==0:
            check(end)
    n=len(trace)
    gap=total/n if n else None
    ns=perf_counter_ns()-t
    cpu_ns=thread_time_ns()-c
    return dict(ns=ns,cpu_ns=cpu_ns,blocks=blocks,n=n,gap=gap,trace=trace,
                overrun=ns>budget_ns*1.1,timeout=ns>budget_ns*2,empty=n==0)


def run_three(v,ids,p,idx,ms,end,group):
    order=ORDERS[idx%6]
    arms={m:run_arm(v,ids,p,m,ms*1000000,end,group) for m in order}
    return dict(order=order,arms=arms)


def warm(p,end):
    for i,(v,ids) in enumerate(pilot_rows()[:4]):
        run_three(v,ids,p,i,6,end,"warm")


def audit(v,ids,p,record,group,end,count):
    alt=View.from_state(world(v,next(stream(v,"substitute"))))
    need(alt==v,"view")
    entries=0
    for m,a in record["arms"].items():
        check(end)
        reset(p)
        rng=stream(alt,group+"/"+DOMAIN[m])
        trace=[]
        for _ in range(a["blocks"]):
            trace.extend(block(alt,ids,p,m,rng))
        need(len(trace)==a["n"] and trace==a["trace"],"fixed-count replay")
        rng=stream(alt,group+"/"+DOMAIN[m])
        for pair in trace[:count]:
            s=world(alt,next(rng))
            for i,result in zip(ids,pair,strict=True):
                need(result==slow(s,i,p,end,int(m=="mix"))[0],"slow scorer")
                entries+=1
    return entries


def pilot():
    t=monotonic()
    end=end_at(65)
    p=Paired()
    warm(p,end)
    rows=[]
    audited=0
    for j,(v,ids) in enumerate(pilot_rows()):
        rec=run_three(v,ids,p,j,40,end,"pilot")
        audited+=audit(v,ids,p,rec,"pilot",end,2)
        for a in rec["arms"].values():
            del a["trace"],a["gap"]
        rows.append(rec)
    try:
        run_arm(deal(1),[0,1],p,"base",40000000,end,"pilot")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted full state")
    save(HERE/"pilot-times.json",rows)
    metrics={}
    for m in MODES:
        arms=[r["arms"][m] for r in rows]
        metrics[m]=dict(ms=[min(a["ns"] for a in arms)/1e6,max(a["ns"] for a in arms)/1e6],
            n=[min(a["n"] for a in arms),median(a["n"] for a in arms),max(a["n"] for a in arms)],
            misses=sum(a["overrun"] or a["empty"] for a in arms))
    report=dict(ms=40,deals=len(rows),verified=audited,code=digest(Path(__file__)),
                timings=digest(HERE/"pilot-times.json"),seconds=monotonic()-t,metrics=metrics)
    save(HERE/"pilot.json",report)
    print(report)


if __name__=="__main__":
    pilot()
