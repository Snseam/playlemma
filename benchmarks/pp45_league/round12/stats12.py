"""Paired, whole-deal reference precision diagnostic. Never choose a model."""
from statistics import mean
from collections import Counter
import numpy as np
from reference12 import (HERE,OLD,PLAN_HASH,N,P,read,save,digest,need,check,end_at,
                         checked,validate_stage,lines,monotonic,process_time,View,deal,
                         references,sample,world,continuation)

LOCK="6bbc5f4e4630fbece3db865818742ba85a0fdea55903cd79d8e097d16c8b38a8"
PARTS=("front","back","full")
FIELDS=("agree8","agree16","change","distance8","distance16","distance_change")


def compare(x,y):
    need(len(x)==len(y)==16,"expected 16 pairs per side")
    details={}
    def sign(z):
        return (z>0)-(z<0)
    for part,a,b in zip(PARTS,(x[:8],x[8:],x),(y[:8],y[8:],y),strict=True):
        old,new=mean(a),mean(b)
        details[part]=dict(old=old,new=new,signs=[sign(old),sign(new)],
                           agreement=int(sign(old)==sign(new)),distance=(old-new)**2)
    f,l,w=[details[z] for z in PARTS]
    agree8=(f["agreement"]+l["agreement"])/2
    dist8=(f["distance"]+l["distance"])/2
    diff=w["distance"]-dist8
    need(diff==-((f["old"]-f["new"])-(l["old"]-l["new"]))**2/4,"squared distance identity")
    return dict(parts=details,agree8=agree8,agree16=w["agreement"],change=w["agreement"]-agree8,
                distance8=dist8,distance16=w["distance"],distance_change=diff)


def trace(v,hands,entry,ids,end):
    gaps=[]
    moves=0
    for h,pair in zip(hands,entry["labels"],strict=True):
        s=world(v,h)
        for i,result in zip(ids,pair,strict=True):
            need(continuation(s,i,end,result["steps"])==result,"illegal trajectory")
            moves+=len(result["steps"])
        gaps.append(pair[1]["net"]-pair[0]["net"])
    return gaps,moves


def deal_row(q,old,new,end):
    check(end)
    need(q["seed"]==old["seed"]==new["seed"],"keys")
    v=View.from_state(deal(q["seed"]))
    left,right=references(v),sample(v)
    x,n=trace(v,left,old,q["ids"],end)
    y,m=trace(v,right,new,q["ids"],end)
    return dict(seed=q["seed"],ids=q["ids"],old_gaps=x,new_gaps=y,steps=[n,m],
                rank_collisions=len(set(left)&set(right)))|compare(x,y)


def describe(rows,k):
    n=len(rows)
    need(n==N,"incomplete")
    draws=np.random.default_rng(P["seeds"][k]).integers(0,n,(P["resamples"],n))
    def interval(values):
        data=np.asarray(values,dtype=float)
        return dict(mean=float(data.mean()),ci95=np.quantile(data[draws].mean(1),[.025,.975]).tolist())
    estimates={key:interval([r[key] for r in rows]) for key in FIELDS}
    summary={}
    for part in PARTS:
        data=[r["parts"][part] for r in rows]
        matrix=[[0]*3 for _ in range(3)]
        for d in data:
            a,b=d["signs"]
            matrix[a+1][b+1]+=1
        summary[part]=dict(agreement=interval([d["agreement"] for d in data]),
            distance=interval([d["distance"] for d in data]),old_by_new_minus_zero_plus=matrix,
            old_ties=sum(matrix[1]),new_ties=sum(r[1] for r in matrix),
            exact_tie_matches=matrix[1][1],matches=sum(d["agreement"] for d in data))
    for j,r in enumerate(rows):
        remaining=rows[:j]+rows[j+1:]
        r["leave_one_out"]={key:mean(o[key] for o in remaining) for key in FIELDS}
    def extremes(key,loo=False):
        vals=[((r["leave_one_out"] if loo else r)[key],r["seed"]) for r in rows]
        lo=min(x for x,_ in vals)
        hi=max(x for x,_ in vals)
        return dict(lo=lo,hi=hi,low_seeds=[s for x,s in vals if x==lo],high_seeds=[s for x,s in vals if x==hi])
    return dict(n=n,estimates=estimates,parts=summary,
        changes=dict(Counter(str(r["change"]) for r in rows)),
        improved=sum(r["change"]>0 for r in rows),worse=sum(r["change"]<0 for r in rows),
        same=sum(r["change"]==0 for r in rows),overlap=sum(r["rank_collisions"] for r in rows),
        steps=[sum(r["steps"][i] for r in rows) for i in (0,1)],
        leave_one_out={field:extremes(field,True) for field in FIELDS},
        extremes={field:extremes(field) for field in ("change","distance8","distance16","distance_change")},
        positive=estimates["change"]["ci95"][0]>0)


def main():
    start,cpu=monotonic(),process_time()
    end=end_at(60)
    need(digest(HERE/"lock.json")==LOCK,"wrong lock")
    rows=checked(end)
    both=validate_stage("pilot")+validate_stage("main")
    results={}
    for k,cohort in rows.items():
        old=lines(OLD/k/"deep.jsonl")
        new=[r for r in both if r["group"]==k]
        metrics=[deal_row(q,x,y,end) for q,x,y in zip(cohort,old,new,strict=True)]
        group=describe(metrics,k)
        dest=HERE/(k+"-per-deal.json")
        save(dest,metrics)
        group["detail_sha"]=digest(dest)
        group["seconds"]=sum(x["seconds"] for x in new)
        results[k]=group
        print(k,group["estimates"],group["leave_one_out"]["change"],group["changes"],flush=True)
    check(end)
    need(checked(end)==rows and digest(HERE/"lock.json")==LOCK,"seal drift")
    need(sum(g["steps"][1] for g in results.values())==sum(read(HERE/(s+".json"))["steps"] for s in ("pilot","main")),"moves")
    report=dict(groups=results,supported=all(g["positive"] for g in results.values()),
                files={f:digest(HERE/f) for f in ("plan.json","lock.json","pilot.json","main.json","stats12.py")},
                seconds=monotonic()-start,cpu=process_time()-cpu)
    save(HERE/"report.json",report)


if __name__=="__main__":
    main()
