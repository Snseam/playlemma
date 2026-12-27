"""One nonforced opening decision. Include sampling in both clocks."""
from pathlib import Path
import sys,ctypes as C
from time import perf_counter_ns, thread_time_ns
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round9"))
import prefix9 as prev
from prefix9 import (need,init,View,State,DECK,remove,show,validate,Paired,deep,save,monotonic,
                     process_time,json,read,check,end_at,digest,deal,continuation,decision,slow)
HERE=Path(__file__).resolve().parent
need(digest(prev.HERE/"prefix9.py")=="24b3a1979dab6e7e453a055cc2cc13ba3ea6f7dfc3e58a55afb8f54e5ffac574","previous code")
MIX=32


def draws(v,n,domain):
    validate(v)
    rng=Random("pp45-r10/"+domain+"/"+show(v.hand))
    pool=remove(DECK,v.hand)
    return [tuple(sorted(rng.sample(pool,15))) for _ in range(n)]


def world(v,h):
    return State((v.hand,h) if v.seat==0 else (h,v.hand),v.seat)


def one(s,i,p):
    opener=s.turn
    s=s.play(s.actions()[i])
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:
            s=s.play(v.actions[0])
            continue
        idx=decision(v,p,True)
        (points,sign),=p.roller.evaluate(v,[idx],[s.hands[1-v.seat]])
        m=1 if v.seat==opener else -1
        bonus=10*(s.bombs[opener]-s.bombs[1-opener])
        need(sign[0] in (-1,1),"terminal")
        return [m*points[0]+bonus,int(m*sign[0]>0)]
    return [s.scores[opener],int(s.winner==opener)]


def estimate(v,ids,n,p,domain,mode):
    hands=draws(v,n,domain)
    if mode=="base":
        native=p.roller.evaluate(v,ids,hands)
        values=[[[net[j],int(sign[j]>0)] for net,sign in native] for j in range(n)]
    else:
        values=[[one(s,i,p) for i in ids] for s in (world(v,h) for h in hands)]
    return dict(values=values,gap=sum(pair[1][0]-pair[0][0] for pair in values)/n)


def timed(v,ids,nbase,p,domain,reverse,end):
    validate(v)
    need(len(set(ids))==len(ids)==2 and all(type(i)==int and 0<=i<len(v.actions) for i in ids),"leads")
    out={}
    blank=(C.c_float*len(p.params))()
    for mode in (("mix","base") if reverse else ("base","mix")):
        check(end)
        need(p.roller.lib.fast11_init(blank,len(blank)),"reset")
        init(p)
        n=MIX if mode=="mix" else nbase
        c,t=thread_time_ns(),perf_counter_ns()
        r=estimate(v,ids,n,p,domain,mode)
        out[mode]=r|dict(ns=perf_counter_ns()-t,cpu_ns=thread_time_ns()-c)
    return out


def pilot_rows():
    f=HERE.parent/"round6/pilot/selection.json"
    need(digest(f)=="92b8efa51d02fc3012d9162b6332d3ec3501cefaa36a780c8a507b9e05a22185","pilot")
    return [(View.from_state(deal(r["seed"])),r["ids"]) for r in read(f)]


def warm(p,end):
    for j,(v,ids) in enumerate(pilot_rows()[:4]):
        timed(v,ids,128,p,"warm",j%2,end)


def pilot():
    t=monotonic()
    end=end_at(90)
    p=Paired()
    warm(p,end)
    rows=pilot_rows()
    raw=[]
    # Four independent passes per stage; only durations inform N.
    def bench(stage,n):
        totals=dict(base=0,mix=0)
        for rep in range(4):
            for j,(v,ids) in enumerate(rows):
                reverse=(rep+j)%2
                r=timed(v,ids,n,p,f"pilot/{stage}/{rep}",reverse,end)
                ns={m:r[m]["ns"] for m in totals}
                raw.append([stage,rep,j,n,reverse,ns])
                for m in totals:
                    totals[m]+=ns[m]
        return dict(n=n,**totals,ratio=totals["mix"]/totals["base"])
    first=bench("initial",128)
    second=bench("refine",max(33,min(384,round(128*first["ratio"]))))
    count=max(33,min(384,round(second["n"]*second["ratio"])))
    final=bench("held_timing",count)
    checked=0
    for j,(v,ids) in enumerate(rows):
        hs=draws(v,count,"audit")
        need(hs[:MIX]==draws(v,MIX,"audit") and hs[:8]!=draws(v,8,"reference"),"streams")
        alt=View.from_state(world(v,hs[-1]))
        a=timed(v,ids,count,p,"audit",j%2,end)
        b=timed(alt,ids,count,p,"audit",1-j%2,end)
        for mode in ("base","mix"):
            need(a[mode]["values"]==b[mode]["values"],"replacement")
            for k in range(8):
                for l,i in enumerate(ids):
                    truth,_=slow(world(v,hs[k]),i,p,end,int(mode=="mix"))
                    need(truth==a[mode]["values"][k][l],"referee")
                    checked+=1
    try:
        decision(world(v,hs[0]),p,True)
    except ValueError:
        pass
    else:
        raise ValueError("full state")
    save(HERE/"pilot-times.json",raw)
    report=dict(base=count,mix=MIX,initial=first,refine=second,held=final,
                continuations_checked=checked,swaps=len(rows),seconds=monotonic()-t,
                sha=digest(HERE/"pilot-times.json"),code=digest(Path(__file__)))
    save(HERE/"pilot.json",report)
    print(report)


if __name__=="__main__":
    pilot()
