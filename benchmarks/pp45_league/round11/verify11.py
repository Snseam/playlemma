"""Verify sealed outcomes at their actual sample counts, with a separate score reduction."""
from fractions import Fraction
from math import isclose
import numpy as np
from deep11 import *


def exact_gaps(trace):
    return Fraction(sum(b[0]-a[0] for a,b in trace),len(trace))


def verify():
    start=monotonic()
    end=end_at(75)
    p=Paired()
    report=read(HERE/"report.json")
    truth=read(HERE/"truth.json")
    need(report["truth"]==digest(HERE/"truth.json") and report["code"]==digest(HERE/"stats11.py"),"report manifest")
    results={}
    for k,rows in locked(end).items():
        check(end)
        path=HERE/k
        target=report["batches"][k]
        need(target["per_deal"]==digest(path/"per-deal.json"),"details")
        need(truth["hashes"][k]==digest(path/"deep.jsonl"),"paths")
        observed=read(path/"per-deal.json")
        labels=lines(path/"deep.jsonl")
        verified=0
        outcomes=0
        rerun=0
        ref_moves=0
        deltas=[]
        ranks=[]
        ref_noise=[]
        rep_noise=[]
        ref_contrib=[]
        late=[]
        for j,(r,d,u) in enumerate(zip(rows,labels,observed,strict=True)):
            check(end)
            need(r["seed"]==d["seed"]==u["seed"],"identity")
            s=deal(r["seed"])
            v=View.from_state(s)
            h=next(stream(v,"substitute"))
            need(h!=s.hands[1-v.seat],"replacement must differ")
            shadow=View.from_state(world(v,h))
            verified+=audit(shadow,r["ids"],p,r,"forecast",end,2)
            arms=r["arms"]
            outcomes+=sum(2*arm["n"] for arm in arms.values())
            for m,arm in arms.items():
                need(arm["ns"]==u["clock"][m]["ns"] and arm["cpu_ns"]==u["clock"][m]["cpu_ns"],"time")
                if arm["ns"]>44000000:
                    late.append([r["seed"],m,arm["ns"]/1e6,arm["cpu_ns"]/1e6,r["order"].index(m)])
            rng=Random("r11.pp45/independent-reference/"+show(shadow.hand))
            pool=remove(DECK,shadow.hand)
            z=[]
            for idx,pair in enumerate(d["labels"]):
                opp=tuple(sorted(rng.sample(pool,15)))
                temp=world(shadow,opp)
                scores=[]
                for lead,res in zip(r["ids"],pair,strict=True):
                    game=temp
                    need(res["steps"][0]==lead,"reference lead")
                    for i in res["steps"]:
                        available=game.actions()
                        need(0<=i<len(available),"legal")
                        game=game.play(available[i])
                        ref_moves+=1
                    need(game.winner is not None and game.scores[v.seat]==res["net"] and
                         (game.winner==v.seat)==bool(res["win"]),"terminal")
                    if idx==0 and j%7==0:
                        need(continuation(temp,lead,end)==res,"fresh deep recompute")
                        rerun+=1
                    scores.append(game.scores[v.seat])
                z.append(scores[1]-scores[0])
            need(len(z)==16 and z==u["reference_gaps"],"reference sample")
            ref=Fraction(sum(z),len(z))
            pred=[exact_gaps(arms[m]["trace"]) for m in MODES]
            err=[(val-ref)**2 for val in pred]
            need(np.allclose(list(map(float,err)),[u["errors"][m] for m in MODES]),"errors")
            deltas.append(err[1]-err[0])
            signs=[int((g>0)-(g<0)==(ref>0)-(ref<0)) for g in pred]
            need(signs==[u["signs"][m] for m in MODES],"sign accuracy")
            ranks.append(signs[1]-signs[0])
            var=sum((i-ref)**2 for i in z)/(len(z)*(len(z)-1))
            ref_noise.append(var)
            rep_noise.append((pred[0]-pred[2])**2/2)
            ref_contrib.append(4*(pred[0]-pred[1])**2*var)
        for key,vec in (("primary",deltas),("rank_delta",ranks)):
            values=list(map(float,vec))
            rng=np.random.default_rng(271111)
            sample=rng.choice(values,(20000,len(vec)),replace=True).mean(1)
            need(isclose(target[key]["mean"],float(mean(vec)),abs_tol=1e-12) and
                 np.allclose(target[key]["ci95"],np.quantile(sample,[.025,.975])),"paired interval")
        need(np.allclose([float((sum(deltas)-val)/(len(deltas)-1)) for val in deltas],
                         [x["omit_delta"] for x in observed]),"all omissions")
        noise=target["noise"]
        need(isclose(noise["pure_variance"]["mean"],float(mean(rep_noise))) and
             isclose(noise["reference_mean_variance"]["mean"],float(mean(ref_noise))) and
             isclose(noise["reference_delta_se"]**2,float(sum(ref_contrib))/len(rows)**2),"noise")
        need(ref_moves==target["steps"],"replay count")
        results[k]=dict(replaced=len(rows),outcomes=outcomes,slow_referee=verified,
                        deep_recomputed=rerun,reference_steps=ref_moves,omissions=len(deltas),late=late)
        print(k,results[k],flush=True)
    summary=dict(checks=results,report=digest(HERE/"report.json"),code=digest(Path(__file__)),
                 lock=digest(HERE/"lock.json"),seconds=monotonic()-start)
    save(HERE/"verified.json",summary)
    print(summary["seconds"],flush=True)


if __name__=="__main__":
    verify()
