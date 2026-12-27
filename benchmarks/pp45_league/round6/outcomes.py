"""Freeze scores before opening real hidden hands for matched labels."""
from features import *
from audit import continuation
from challenge.student import pack
import numpy as np
from math import sqrt


def report(scores,labels):
    n=len(scores)
    if n!=32 or len(labels)!=n:
        raise ValueError("size")
    y=np.array(labels,dtype=int)
    rank=np.argsort(np.argsort(-np.array(scores),kind="stable"))
    k=int(y[rank<n//4].sum())
    positives=int(sum(labels))
    stats=dict(positives=positives,hits=k,expected=.25,selected=np.where(rank<n//4)[0].tolist())
    if not positives:
        return dict(**stats,status="insufficient",coverage=None)
    p=k/positives
    z=1.959963984540054
    w=z*z/positives
    r=z*sqrt((p*(1-p)+w/4)/positives)
    wilson=[(p+w/2+sign*r)/(1+w) for sign in (-1,1)]
    ids=np.random.default_rng(270606).integers(0,n,(20000,n))
    resampled=np.take_along_axis(y[ids],np.argsort(rank[ids],axis=1),axis=1)
    total=resampled.sum(1)
    good=total>0
    ci=np.quantile(resampled[good,:n//4].sum(1)/total[good],[.025,.975]).tolist()
    status="insufficient" if positives<10 else "pass" if min(wilson[0],ci[0])>.25 else "fail"
    return dict(**stats,coverage=p,bootstrap=ci,wilson=wilson,defined=int(good.sum()),status=status)


def evaluate(name,end):
    t=monotonic()
    f=HERE/name
    items=read(f/"selection.json")
    m=read(f/"receipt.json")
    inputs=read(f/"input.json")
    for fn,key in (("turns.cjs","file"),("jobs.json","digest"),("sample.json","result")):
        if digest(f/fn)!=m[key]:
            raise ValueError("hash")
    if (m["file"]!=read(HERE/"oracle.json")["receipt"]["file"] or m["count"]!=2048
        or m["n"]!=1 or m["repetitions"]!=1 or len(items)!=32 or
        any(digest(f/fn)!=h for fn,h in inputs["hashes"].items())):
        raise ValueError("input drift")
    rows=read(f/"sample.json")
    jobs=read(f/"jobs.json")
    scores=[]
    for i,q in enumerate(items):
        v=View.from_state(deal(q["seed"]))
        if jobs[64*i:64*(i+1)]!=public(v,q["ids"],64,end):
            raise ValueError("public sample drift")
        hit=[0,0]
        for idx in range(i*64,i*64+64):
            for j,vals in enumerate(rows[idx]):
                if len(vals)!=len(jobs[idx]["rests"][j]) or not all(type(z)==int and 0<=z<=15 for z in vals):
                    raise ValueError("missing reply")
                hit[j]+=int(len(vals)>1 and max(vals)-min(vals)>=2)
        scores.append(max(hit))
    emit(f/"frozen.json",dict(scores=scores,n=64,output=m["result"]))
    labels=[]
    actor=Paired()
    with (f/"paths.jsonl").open("x") as out:
        for q in items:
            check(end)
            s=deal(q["seed"])
            v=View.from_state(s)
            if not actor.roller.lib.fast11_init(actor.params,len(actor.params)):
                raise ValueError("weights")
            native=actor.roller.evaluate(v,q["ids"],[s.hands[1-s.turn]])
            quick=[int(b[0]>0) for a,b in native]
            paths=[continuation(s,a,end) for a in q["ids"]]
            for j,p in enumerate(paths):
                if continuation(s,q["ids"][j],end,p["steps"])!=p:
                    raise ValueError("referee")
            labels.append(quick!=[g["win"] for g in paths])
            print(json.dumps(dict(seed=q["seed"],quick=quick,paths=paths)),file=out,flush=True)
    result=dict(**report(scores,labels),frozen=digest(f/"frozen.json"),paths=digest(f/"paths.jsonl"),
                seconds=monotonic()-t)
    emit(f/"report.json",result)
    print(name,result,flush=True)


if __name__=="__main__":
    end=end_at(95)
    for name in sys.argv[1:]:
        evaluate(name,end)
