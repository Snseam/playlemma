"""Verify the frozen sample, including hidden-hand replacement and exact rational losses."""
from fractions import Fraction
from statistics import mean
import numpy as np
from truth10 import *


def verify():
    t=monotonic()
    end=end_at(45)
    p=Paired()
    report=read(HERE/"report.json")
    truth=read(HERE/"truth.json")
    need(truth["lock"]==digest(HERE/"lock.json"),"wrong lock")
    checks={}
    for name,rows in locked().items():
        f=HERE/name
        need(digest(f/"deep.jsonl")==truth["hashes"][name],"label digest")
        differences=[]
        agreement=[]
        outcomes=refereed=0
        obs=read(f/"leave-one-out.json")
        for r,d,o in zip(rows,lines(f/"deep.jsonl"),obs,strict=True):
            check(end)
            need(r["seed"]==d["seed"]==o["seed"],"row order")
            s=deal(r["seed"])
            v=View.from_state(s)
            h=next(h for h in draws(v,4,"replacement") if h!=s.hands[1-v.seat])
            alt=View.from_state(world(v,h))
            init(p)
            ref=mean([Fraction(right["net"]-left["net"]) for left,right in d["labels"]])
            need(len(d["labels"])==PLAN["reference"] and float(ref)==o["ref"],"deep mean")
            errs=[]
            ranking=[]
            for m in ("base","mix"):
                y=estimate(alt,r["ids"],PLAN[m],p,"forecast",m)
                need(y["values"]==r["trace"][m]["values"],"hidden substitution")
                outcomes+=len(y["values"])*2
                for j,hand in enumerate(draws(alt,2,"forecast")):
                    for k,i in enumerate(r["ids"]):
                        slow_value,_=slow(world(alt,hand),i,p,end,int(m=="mix"))
                        need(slow_value==y["values"][j][k],"native consistency")
                        refereed+=1
                z=mean([Fraction(right[0]-left[0]) for left,right in y["values"]])
                errs.append((z-ref)**2)
                ranking.append(int((z>0)-(z<0)==(ref>0)-(ref<0)))
            need(np.allclose(list(map(float,errs)),o["errors"]) and ranking==o["ranking"],"per-deal errors or signs")
            differences.append(errs[1]-errs[0])
            agreement.append(ranking[1]-ranking[0])
        omit=[float(mean(differences[:j]+differences[j+1:])) for j in range(len(rows))]
        need(np.allclose(omit,[o["omit_delta"] for o in obs]),"leave one out")
        for field,vector in (("primary",differences),("ranking",agreement)):
            simulated=np.random.default_rng(271010).choice(list(map(float,vector)),(20000,len(rows)),replace=True).mean(1)
            delta=report[name][field]["delta"]
            need(np.allclose(np.quantile(simulated,[0.025,0.975]),delta["ci95"]) and
                 abs(delta["mean"]-float(mean(vector)))<1e-10,"bootstrap")
        checks[name]=dict(swapped=len(rows),outcomes=outcomes,refereed=refereed,omissions=len(omit),
                          positive_omissions=sum(x>0 for x in omit),negative_omissions=sum(x<0 for x in omit),
                          details=digest(f/"leave-one-out.json"))
    evidence=dict(checks=checks,seconds=monotonic()-t,report=digest(HERE/"report.json"),
                  lock=digest(HERE/"lock.json"),code=digest(Path(__file__)))
    save(HERE/"verified.json",evidence)
    print(evidence)


if __name__=="__main__":
    verify()
