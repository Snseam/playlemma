"""Offline matched labels only after both cohorts' features are locked."""
from math import comb,sqrt
import numpy as np
from flip import *


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def population():
    lock=read(HERE/"lock.json")
    need(lock["plan"]==digest(HERE/"plan.json") and lock["screen"]==digest(HERE/"screen.json"),"lock")
    need(read(HERE/"pilot.json")["code"]==digest(HERE/"flip.py"),"pilot code")
    scan=read(HERE/"screen.json")
    need(scan["sha"]==digest(HERE/"screen.jsonl"),"screen hash")
    source=lines(HERE/"screen.jsonl")
    data={}
    for b,start in PLAN["batches"].items():
        f=HERE/b/"features.jsonl"
        need(digest(f)==lock["manifest"][b]["sha"],"feature hash")
        rows=lines(f)
        keep=[(s,ids,n) for k,s,ids,n in source if k==b]
        need([s for s,_,_ in keep]==list(range(start,start+scan["scanned"][b])),"missing screened deal")
        chosen=[(s,ids) for s,ids,n in keep if ids[0]!=ids[1]]
        need([(r["seed"],r["ids"]) for r in rows]==chosen and len(chosen)==PLAN["target"],"population")
        for r in rows:
            need(len(r["trace"])==PLAN["worlds"] and all(len(g)==2 for g in r["trace"]),"denominator")
            need(all(r[k]==v for k,v in summarize(r["trace"]).items()),"counts")
        data[b]=rows
    return data


def metric(rows,labels):
    n=len(rows)
    y=np.array(labels,dtype=int)
    need(n==len(y)==PLAN["target"],"population")
    scores=np.array([r["score"] for r in rows])
    rank=np.argsort(np.argsort(-scores,kind="stable"))
    selected=rank<n//4
    count=int(sum(y))
    k=int(y[selected].sum())
    examples={}
    for name,mask in (("missed",~selected & (y==1)),("false_alarm",selected & (y==0))):
        examples[name]=[dict(seed=r["seed"],score=r["score"],rank=int(i)+1)
                        for r,i,m in zip(rows,rank,mask) if m][:3]
    report=dict(deals=n,positives=count,selected=int(sum(selected)),covered=k,baseline=.25,
                worlds_per_lead=PLAN["worlds"],reply_sets=2*n*PLAN["worlds"],
                continuations=4*n*PLAN["worlds"],competitive=sum(sum(r["eligible"]) for r in rows),
                flips=sum(sum(r["flips"]) for r in rows),examples=examples,
                ranking=[rows[i]["seed"] for i in np.argsort(rank).tolist()])
    if not count:
        return report|dict(status="insufficient")
    p=k/count
    z=1.959963984540054
    w=z*z/count
    radius=z*sqrt((p*(1-p)+w/4)/count)
    wilson=[(p+w/2+t*radius)/(1+w) for t in (-1,1)]
    ids=np.random.default_rng(270707).integers(0,n,(20000,n))
    ordered=np.take_along_axis(y[ids],np.argsort(rank[ids],axis=1),axis=1)
    den=ordered.sum(1)
    ok=den>0
    boot=ordered[ok,:n//4].sum(1)/den[ok]
    ci=np.quantile(boot,[.025,.975]).tolist()
    tail=sum(comb(count,j)*comb(n-count,n//4-j) for j in range(k,min(count,n//4)+1))/comb(n,n//4)
    status="insufficient" if count<10 else "pass" if min(ci[0],wilson[0])>.25 else "fail"
    return report|dict(coverage=p,bootstrap95=ci,wilson95=wilson,defined=len(boot),tail=tail,status=status)


def label(r,p,end):
    s=deal(r["seed"])
    v=View.from_state(s)
    init(p)
    fast=p.roller.evaluate(v,r["ids"],[s.hands[1-s.turn]])
    arms=[]
    for i,(points,signs) in zip(r["ids"],fast,strict=True):
        init(p)
        score,steps=referee_e11(s,i,p,end)
        need(score==[points[0],signs[0]],"fast native")
        quick=dict(steps=steps,net=points[0],win=int(signs[0]==1))
        full=continuation(s,i,end)
        arms.append(dict(fast=quick,deep=full))
    return dict(seed=r["seed"],arms=arms,positive=any(a["fast"]["win"]!=a["deep"]["win"] for a in arms))


def replay(rows,paths,end):
    y=[]
    steps=0
    for r,g in zip(rows,paths,strict=True):
        need(r["seed"]==g["seed"],"seed")
        s=deal(r["seed"])
        changed=False
        for i,a in zip(r["ids"],g["arms"],strict=True):
            for k in ("fast","deep"):
                need(continuation(s,i,end,a[k]["steps"])==a[k],"illegal or score")
                steps+=len(a[k]["steps"])
            changed|=a["fast"]["win"]!=a["deep"]["win"]
        need(g["positive"]==changed,"label")
        y.append(changed)
    return y,steps


def main():
    end=end_at(155)
    data=population()
    p=Paired()
    for b,rows in data.items():
        t,c=monotonic(),process_time()
        folder=HERE/b
        f=folder/"paths.jsonl"
        with f.open("x") as out:
            for r in rows:
                check(end)
                print(json.dumps(label(r,p,end),separators=(",",":")),file=out,flush=True)
        y,steps=replay(rows,lines(f),end)
        report=metric(rows,y)|dict(steps=steps,paths=digest(f),lock=digest(HERE/"lock.json"),
                                   seconds=monotonic()-t,cpu=process_time()-c)
        save(folder/"report.json",report)
        print(b,{k:v for k,v in report.items() if k!="ranking"},flush=True)


if __name__=="__main__":
    main()
