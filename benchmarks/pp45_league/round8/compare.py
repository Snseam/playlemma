"""Locked, matched evaluation using the round 7 referee and coverage definitions."""
import numpy as np
from cross import *
from evaluate import metric, label, replay, lines

need(digest(old.HERE/"evaluate.py")=="65e88ad5c9e6a88749ab4d5f5c8b60641c7646d62d7487312745addb85dd636d","label/evaluation code")


def load_rows():
    lock=read(HERE/"lock.json")
    need(lock["plan"]==digest(HERE/"plan.json") and lock["screen"]==digest(HERE/"screen.json"),"lock")
    need(read(HERE/"pilot.json")["code"]==digest(HERE/"cross.py"),"pilot source")
    scan=read(HERE/"screen.json")
    need(scan["sha"]==digest(HERE/"screen.jsonl"),"scan")
    source=lines(HERE/"screen.jsonl")
    data={}
    for b,start in PLAN["batches"].items():
        path=HERE/b/"features.jsonl"
        need(digest(path)==lock["manifest"][b]["sha"],"feature digest")
        rows=lines(path)
        cohort=[(s,ids) for k,s,ids,n in source if k==b]
        need([s for s,_ in cohort]==list(range(start,start+scan["scanned"][b])),"missing seeds")
        need([(r["seed"],r["ids"]) for r in rows]==[(s,i) for s,i in cohort if i[0]!=i[1]],"selection")
        need(len(rows)==PLAN["target"]==old.PLAN["target"],"count")
        for r in rows:
            for obj in (r,r["control"]):
                trace=obj["trace"]
                need(len(trace)==PLAN["worlds"]==old.PLAN["worlds"] and all(len(g)==2 for g in trace),"denominator")
                need(all(obj[k]==v for k,v in summarize(trace).items()),"summary")
            need(r["root_calls"]==sum(z[1] for g in r["trace"] for z in g),"root budget")
        data[b]=rows
    return data


def paired(rows,labels):
    n=len(rows)
    ref=[r["control"]|dict(seed=r["seed"]) for r in rows]
    a,b=metric(rows,labels),metric(ref,labels)
    base=dict(new=a,control=b,root_calls=sum(r["root_calls"] for r in rows))
    if not sum(labels):
        return base|dict(status="insufficient")
    # Use identical sample indices, reselecting the top quartile in each draw.
    x=np.random.default_rng(270707).integers(0,n,(20000,n))
    y=np.asarray(labels,dtype=int)
    den=y[x].sum(axis=1)
    ok=den>0
    def counts(summary):
        pos={s:i for i,s in enumerate(summary["ranking"])}
        ranks=np.array([pos[r["seed"]] for r in rows])
        chosen=ranks<n//4
        order=np.argsort(ranks[x],axis=1)
        hits=np.take_along_axis(y[x],order[:,:n//4],axis=1).sum(1)
        boot=hits[ok]/den[ok]
        need(np.allclose(np.quantile(boot,[.025,.975]),summary["bootstrap95"]),"draw mismatch")
        return chosen,boot
    aa,xa=counts(a)
    bb,xb=counts(b)
    ci=np.quantile(xa-xb,[.025,.975]).tolist()
    status="insufficient" if a["positives"]<10 else "pass" if a["status"]=="pass" and ci[0]>0 else "fail"
    return base|dict(delta=a["coverage"]-b["coverage"],ci95=ci,
                     positive_both=int(y[aa&bb].sum()),positive_new_only=int(y[aa&~bb].sum()),
                     positive_old_only=int(y[bb&~aa].sum()),overlap=int((aa&bb).sum()),status=status)


def main():
    t=monotonic()
    end=end_at(160)
    data=load_rows()
    p=Paired()
    for b,rows in data.items():
        start=monotonic()
        f=HERE/b
        paths=f/"paths.jsonl"
        with paths.open("x") as out:
            for r in rows:
                check(end)
                print(json.dumps(label(r,p,end),separators=(",",":")),file=out,flush=True)
        games_saved=lines(paths)
        y,steps=replay(rows,games_saved,end)
        report=paired(rows,y)|dict(steps=steps,paths=digest(paths),lock=digest(HERE/"lock.json"),
                                   elapsed=monotonic()-start)
        save(f/"report.json",report)
        print(b,{k:v if k not in ("new","control") else {j:w for j,w in v.items() if j!="ranking"}
                 for k,v in report.items()},flush=True)
    print("total",monotonic()-t,flush=True)


if __name__=="__main__":
    main()
