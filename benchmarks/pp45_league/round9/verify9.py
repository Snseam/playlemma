"""Recompute all short trajectories and independently check the reported paired loss."""
from truth9 import *
import numpy as np


def verify():
    t=monotonic()
    end=end_at(65)
    report=read(HERE/"report.json")
    manifest=read(HERE/"truth.json")
    p=Paired()
    results={}
    for b,rows in locked().items():
        f=HERE/b
        need(digest(f/"deep.jsonl")==manifest["hashes"][b],"reference digest")
        data=lines(f/"deep.jsonl")
        obs=read(f/"errors.json")
        n=handed=states=0
        diffs=[]
        for r,d,o in zip(rows,data,obs,strict=True):
            check(end)
            s=deal(r["seed"])
            v=View.from_state(s)
            alt=next(z for z in worlds(v,6) if z.hands[1-v.seat]!=s.hands[1-v.seat])
            need(scores(View.from_state(alt),r["ids"],6,p,end,True)[0]==r["trace"],"swap/slow policy")
            totals=[0,0,0]
            for sim,pair,refs in zip(worlds(v,6),r["trace"],d["labels"],strict=True):
                for k,(lead,(base,mix),g) in enumerate(zip(r["ids"],pair,refs,strict=True)):
                    sign=2*k-1
                    need(continuation(sim,lead,end,g["steps"])==g,"deep path")
                    states+=len(g["steps"])
                    n+=1
                    handed+=int(mix[3]==3)
                    for j,x in enumerate((base[0],mix[0],g["net"])):
                        totals[j]+=sign*x
            err=[(z-totals[2])**2/36 for z in totals[:2]]
            need(np.allclose(err,o["primary"]) and o["seed"]==r["seed"],"MSE")
            diffs.append(err[1]-err[0])
        rng=np.random.default_rng(270909)
        draws=rng.choice(diffs,(20000,len(rows)),replace=True).mean(1)
        target=report[b]["primary"]["delta"]
        need(np.allclose(np.quantile(draws,[.025,.975]),target["ci95"]) and
             abs(sum(diffs)/len(rows)-target["mean"])<1e-9,"paired resample")
        results[b]=dict(world_leads=n,fast_verified=2*n,swapped=len(rows),handoffs=handed,deep_steps=states)
    out=dict(checks=results,seconds=monotonic()-t,report=digest(HERE/"report.json"))
    save(HERE/"verified.json",out)
    print(out)


if __name__=="__main__":
    verify()
