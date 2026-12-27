"""Deal-paired primary comparison and diagnostics on all common worlds."""
from truth9 import *
import numpy as np


def paired(x):
    x=np.asarray(x,dtype=float)
    index=np.random.default_rng(270909).integers(0,len(x),(20000,len(x)))
    def ci(a):
        return dict(mean=float(a.mean()),ci95=np.quantile(a[index].mean(1),[.025,.975]).tolist())
    return dict(e11=ci(x[:,0]),mix=ci(x[:,1]),delta=ci(x[:,1]-x[:,0]))


def summarize(b,rows,end):
    path=HERE/b/"deep.jsonl"
    records=lines(path)
    pairs=[]
    steps=0
    for r,d in zip(rows,records,strict=True):
        check(end)
        need(d["seed"]==r["seed"],"seed")
        v=View.from_state(deal(r["seed"]))
        for s,pair in zip(worlds(v,PLAN["worlds"]),d["labels"],strict=True):
            for i,g in zip(r["ids"],pair,strict=True):
                need(continuation(s,i,end,g["steps"])==g,"deep replay")
                steps+=len(g["steps"])
        ref=np.array([[[g["net"],g["win"]] for g in p] for p in d["labels"]])
        base=np.array([[x[0] for x in pair] for pair in r["trace"]])
        mix=np.array([[x[1][:2] for x in pair] for pair in r["trace"]])
        allscores=np.stack([base,mix,ref])
        gap=allscores[:,:,1,0]-allscores[:,:,0,0]
        y=gap.mean(axis=1)
        pred=allscores[:2,:,:,1]
        pairs.append(dict(seed=r["seed"],gap=y.tolist(),primary=((y[:2]-y[2])**2).tolist(),
                       world=((gap[:2]-gap[2])**2).mean(1).tolist(),
                       mismatch=(pred!=ref[:,:,1]).mean((1,2)).tolist(),
                       ranking=(np.sign(y[:2])==np.sign(y[2])).astype(int).tolist()))
    m={k:paired([r[k] for r in pairs]) for k in ("primary","world","mismatch","ranking")}
    worst=sorted(pairs,key=lambda r:r["primary"][1]-r["primary"][0],reverse=True)
    cost=np.sum([r["cost"] for r in rows],axis=0)
    save(HERE/b/"errors.json",pairs)
    return dict(**m,n=len(rows),ref_ties=sum(r["gap"][2]==0 for r in pairs),steps=steps,
                largest_regression=worst[0],largest_gain=worst[-1],seconds=cost.tolist(),
                reference_seconds=sum(d["seconds"] for d in records),ratio=float(cost[1]/cost[0]),
                pass_primary=m["primary"]["delta"]["ci95"][1]<0)


def main():
    end=end_at(65)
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
