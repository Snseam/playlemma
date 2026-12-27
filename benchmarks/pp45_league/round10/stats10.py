"""Paired errors against an external Monte Carlo label shared across estimators."""
from truth10 import *
import numpy as np


def paired(x):
    x=np.array(x,dtype=float)
    ids=np.random.default_rng(271010).integers(0,len(x),(20000,len(x)))
    def ci(a):
        return dict(mean=float(a.mean()),ci95=np.quantile(a[ids].mean(1),[.025,.975]).tolist())
    return dict(base=ci(x[:,0]),mix=ci(x[:,1]),delta=ci(x[:,1]-x[:,0]))


def summarize(b,rows,end):
    f=HERE/b
    paths=lines(f/"deep.jsonl")
    modes=("base","mix")
    metrics=[]
    steps=0
    collisions=0
    for index,(r,d) in enumerate(zip(rows,paths,strict=True)):
        check(end)
        need(d["seed"]==r["seed"] and r["reverse"]==(index+int(b=="b"))%2,"order")
        v=View.from_state(deal(r["seed"]))
        hands=draws(v,PLAN["reference"],"reference")
        base=draws(v,PLAN["base"],"forecast")
        need(base[:MIX]==draws(v,MIX,"forecast"),"prefix")
        collisions+=len(set(hands).intersection(base))
        ref=0
        for h,pair in zip(hands,d["labels"],strict=True):
            s=world(v,h)
            for i,g in zip(r["ids"],pair,strict=True):
                need(continuation(s,i,end,g["steps"])==g,"replay")
                steps+=len(g["steps"])
            ref+=pair[1]["net"]-pair[0]["net"]
        ref/=len(hands)
        gaps=[]
        for m in modes:
            pred=r["trace"][m]
            x=sum(p[1][0]-p[0][0] for p in pred["values"])/PLAN[m]
            need(x==pred["gap"],"forecast gap")
            gaps.append(x)
        errors=[(g-ref)**2 for g in gaps]
        metrics.append(dict(seed=r["seed"],gap=gaps,ref=ref,errors=errors,delta=errors[1]-errors[0],
            ranking=[int(np.sign(x)==np.sign(ref)) for x in gaps]))
    primary=paired([x["errors"] for x in metrics])
    rank=paired([x["ranking"] for x in metrics])
    for r in metrics:
        r["omit_delta"]=(primary["delta"]["mean"]*len(rows)-r["delta"])/(len(rows)-1)
    save(f/"leave-one-out.json",metrics)
    def elapsed(field):
        return [sum(r["trace"][m][field] for r in rows)/1e6 for m in modes]
    wall=elapsed("ns")
    ratio=wall[1]/wall[0]
    qualified=PLAN["ratio"][0]<=ratio<=PLAN["ratio"][1]
    return dict(n=len(rows),primary=primary,ranking=rank,steps=steps,
                ties=sum(x["ref"]==0 for x in metrics),improved=sum(x["delta"]<0 for x in metrics),
                minimum=min(metrics,key=lambda x:x["omit_delta"]),maximum=max(metrics,key=lambda x:x["omit_delta"]),
                wall_ms=wall,cpu_ms=elapsed("cpu_ns"),ratio=ratio,budget_ok=qualified,
                passed=qualified and primary["delta"]["ci95"][1]<0,collisions=collisions,
                deep_seconds=sum(d["seconds"] for d in paths))


def main():
    end=end_at(50)
    data=locked()
    manifest=read(HERE/"truth.json")
    need(manifest["lock"]==digest(HERE/"lock.json"),"lock")
    reports={}
    for b,rows in data.items():
        need(manifest["hashes"][b]==digest(HERE/b/"deep.jsonl"),"labels")
        reports[b]=summarize(b,rows,end)
        print(b,reports[b],flush=True)
    save(HERE/"report.json",reports)


if __name__=="__main__":
    main()
