"""Paired by public opening. No filtering by runtime, gap, confidence, or label."""
from collections import Counter
from math import sqrt
from statistics import variance
import numpy as np
from deep11 import *


def sign(x):
    return int(x>0)-int(x<0)


def timing(rows):
    stats={}
    for m in MODES:
        records=[r["arms"][m] for r in rows]
        stats[m]={}
        for key,unit,scale in [("ns","wall_ms",1e6),("cpu_ns","cpu_ms",1e6),("n","pairs",1)]:
            xs=[r[key]/scale for r in records]
            stats[m][unit]=dict(min=min(xs),median=median(xs),max=max(xs),total=sum(xs))
        stats[m]["empty"]=sum(a["empty"] for a in records)
        stats[m]["timeouts"]=sum(a["timeout"] for a in records)
        stats[m]["overrun"]=sum(a["overrun"] for a in records)
        stats[m]["miss_rate"]=stats[m]["overrun"]/len(rows)
    ratios=[r["arms"]["mix"]["ns"]/r["arms"]["base"]["ns"] for r in rows]
    bad=[r["seed"] for r,t in zip(rows,ratios,strict=True)
         if not .90<=t<=1.10 or any(a["overrun"] or a["timeout"] or a["empty"] for a in r["arms"].values())]
    return dict(arms=stats,bad=bad,miss_rate=len(bad)/len(rows),
                ratio_range=[min(ratios),max(ratios)],ratio_bad=sum(not .9<=v<=1.1 for v in ratios),
                ratio_total=stats["mix"]["wall_ms"]["total"]/stats["base"]["wall_ms"]["total"],
                order_counts=dict(Counter("-".join(r["order"]) for r in rows)))


def metric(row,d,end):
    need(row["seed"]==d["seed"],"reference key")
    v=View.from_state(deal(row["seed"]))
    labels=d["labels"]
    hands=references(v)
    steps=0
    gaps=[]
    for h,pair in zip(hands,labels,strict=True):
        state=world(v,h)
        for i,entry in zip(row["ids"],pair,strict=True):
            need(continuation(state,i,end,entry["steps"])==entry,"replay")
            steps+=len(entry["steps"])
        gaps.append(pair[1]["net"]-pair[0]["net"])
    ref=mean(gaps)
    var=variance(gaps)/len(gaps)
    predicted={m:row["arms"][m]["gap"] for m in MODES}
    errs={m:(g-ref)**2 for m,g in predicted.items()}
    signs={m:int(sign(g)==sign(ref)) for m,g in predicted.items()}
    half=[mean(gaps[:8]),mean(gaps[8:])]
    clock={m:{k:v for k,v in row["arms"][m].items() if k!="trace"} for m in MODES}
    collisions={}
    samples={}
    for m in MODES:
        samples[m]=list(islice(stream(v,"forecast/"+DOMAIN[m]),clock[m]["n"]))
        collisions[m]=len(set(samples[m])&set(hands))
    n=min(map(len,[samples["base"],samples["mix"]]))
    need(samples["base"][:n]==samples["mix"][:n],"common draws")
    return dict(seed=row["seed"],ids=row["ids"],clock=clock,order=row["order"],
        ratio=clock["mix"]["ns"]/clock["base"]["ns"],gap=predicted,ref=ref,
        reference_gaps=gaps,reference_mean_variance=var,ref_halves=half,
        reference_sign_agree=int(sign(half[0])==sign(half[1])),errors=errs,signs=signs,
        delta=errs["mix"]-errs["base"],rank_delta=signs["mix"]-signs["base"],
        repeat_delta=errs["repeat"]-errs["base"],
        pure_variance=(predicted["base"]-predicted["repeat"])**2/2,
        reference_delta_var=4*(predicted["mix"]-predicted["base"])**2*var,
        collisions=collisions,replay_steps=steps)


def summarize(k,rows,end):
    data=lines(HERE/k/"deep.jsonl")
    records=[metric(r,d,end) for r,d in zip(rows,data,strict=True)]
    n=len(records)
    indices=np.random.default_rng(PLAN["resample_seed"]).integers(0,n,size=(PLAN["bootstrap"],n))
    def ci(array):
        x=np.array(array,dtype=float)
        return dict(mean=float(x.mean()),ci95=np.quantile(x[indices].mean(1),[.025,.975]).tolist())
    def column(key):
        return ci([r[key] for r in records])
    def arms(key):
        return {m:ci([r[key][m] for r in records]) for m in MODES}
    for j,r in enumerate(records):
        remaining=records[:j]+records[j+1:]
        r["omit_delta"]=mean(x["delta"] for x in remaining)
        r["omit_rank_delta"]=mean(x["rank_delta"] for x in remaining)
    def influence(key):
        pairs=[(r[key],r["seed"]) for r in records]
        return dict(minimum=min(pairs),maximum=max(pairs),negative=sum(x<0 for x,_ in pairs))
    clock=timing(rows)
    primary=column("delta")
    need(len(clock["bad"])==read(HERE/"lock.json")["counts"][k]["misses"],"budget count")
    save(HERE/k/"per-deal.json",records)
    noise=dict(pure_variance=column("pure_variance"),reference_mean_variance=column("reference_mean_variance"),
               reference_halves_sign=column("reference_sign_agree"),
               reference_delta_se=sqrt(sum(r["reference_delta_var"] for r in records))/n,
               repeat_minus_base=column("repeat_delta"))
    return dict(n=n,timing=clock,mses=arms("errors"),primary=primary,sign=arms("signs"),rank_delta=column("rank_delta"),
                reference_ties=sum(r["ref"]==0 for r in records),improved=sum(r["delta"]<0 for r in records),
                loo=influence("omit_delta"),rank_loo=influence("omit_rank_delta"),noise=noise,
                overlaps={m:sum(r["collisions"][m] for r in records) for m in MODES},
                steps=sum(r["replay_steps"] for r in records),deep_seconds=sum(r["seconds"] for r in data),
                budget_ok=not clock["bad"],passed=not clock["bad"] and primary["ci95"][1]<0,
                per_deal=digest(HERE/k/"per-deal.json"))


def main():
    start=monotonic()
    end=end_at(70)
    cohorts=locked(end)
    truth=read(HERE/"truth.json")
    need(truth["lock"]==digest(HERE/"lock.json") and truth["code"]==digest(HERE/"deep11.py"),"reference manifest")
    report={}
    for k,rows in cohorts.items():
        check(end)
        need(truth["hashes"][k]==digest(HERE/k/"deep.jsonl"),"reference file")
        report[k]=summarize(k,rows,end)
        print(k,report[k],flush=True)
    obj=dict(batches=report,seconds=monotonic()-start,passed=all(r["passed"] for r in report.values()),
             plan=digest(HERE/"plan.json"),truth=digest(HERE/"truth.json"),code=digest(Path(__file__)))
    save(HERE/"report.json",obj)


if __name__=="__main__":
    main()
