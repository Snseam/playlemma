"""Independent chronological replay and paired deal inference."""
from trial13 import *
import numpy as np
from fractions import Fraction


def ci(values):
    x=np.array(values,dtype=float)
    rng=np.random.default_rng(P["resample_seed"])
    # Partition the draws to bound memory, without changing the RNG order.
    means=np.concatenate([rng.choice(x,(1000,len(x)),replace=True).mean(1) for _ in range(20)])
    return dict(mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())


def verify(v,ids,hands,paths,end):
    moves=0
    differences=[]
    for h,pair in zip(hands,paths,strict=True):
        scores=[]
        for i,result in zip(ids,pair,strict=True):
            check(end)
            s=world(v,h)
            need(result["steps"][0]==i,"fixed lead")
            for action in result["steps"]:
                options=s.actions()
                need(type(action)==int and 0<=action<len(options),"invalid")
                s=s.play(options[action])
                moves+=1
            need(s.winner is not None and s.scores[v.seat]==result["net"] and
                 int(s.winner==v.seat)==result["win"],"terminal")
            scores.append(s.scores[v.seat])
        differences.append(scores[1]-scores[0])
    return differences,moves


def sign(x):
    return int(x>0)-int(x<0)


def review(end):
    t=monotonic()
    data=validate_lock()
    truth=read(HERE/"holdout.json")
    need(truth["lock"]==digest(HERE/"lock.json") and truth["sha"]==digest(HERE/"holdout.jsonl"),"seals")
    hold=rows("holdout.jsonl")
    need([r["seed"] for r in hold]==[r["seed"] for r in data if r["paths"]],"holdout identities")
    it=iter(hold)
    metrics=[]
    moves=overlap=0
    p=Paired()
    for q in data:
        check(end)
        s=deal(q["seed"])
        v=View.from_state(s)
        alt=substitute(s)
        row=dict(seed=q["seed"],ids=q["ids"],switch=q["switch"],gated=0,positive=0,always=0)
        if q["paths"]:
            need(leads(alt,p)==(q["ids"],q["n"]),"swapped candidates")
            xs,ys=[draws(alt,P[m],8) for m in ("selection","holdout")]
            need(xs==draws(v,P["selection"],8) and ys==draws(v,P["holdout"],8) and xs!=ys,"streams")
            overlap+=len(set(xs)&set(ys))
            x,a=verify(alt,q["ids"],xs,q["paths"],end)
            y,b=verify(alt,q["ids"],ys,next(it)["paths"],end)
            moves+=a+b
            gap=Fraction(sum(x),8)
            se2=sum((z-gap)**2 for z in x)/56
            need((gap>0 and gap**2>se2)==q["switch"] and float(gap)==q["gap"] and
                 abs(float(se2)-q["se"]**2)<1e-9,"confidence")
            held=mean(y)
            row.update(selection=x,holdout=y,gap=mean(x),se=q["se"],held=held,
                       gated=held if q["switch"] else 0,positive=held if gap>0 else 0,
                       always=held,agree=int(sign(gap)==sign(held)))
        metrics.append(row)
    changed=[r for r in metrics if r["switch"]]
    diff=[r for r in metrics if "held" in r]
    n=len(metrics)
    total=sum(x["gated"] for x in metrics)
    for r in metrics:
        r["omit"]=(total-r["gated"])/(n-1)
        if "held" in r:
            r["omit_disagreements"]=(total-r["gated"])/(len(diff)-1)
    def describe(items):
        measures={m:ci([x[m] for x in items]) for m in ("gated","positive","always")}
        return measures
    def signs(items):
        return dict(n=len(items),agree=sum(x["agree"] for x in items),pos=sum(x["held"]>0 for x in items),
                    ties=sum(x["held"]==0 for x in items),neg=sum(x["held"]<0 for x in items))
    check(end)
    full=describe(metrics)
    disagreement=describe(diff)
    low=min(metrics,key=lambda r:r["omit"])
    high=max(metrics,key=lambda r:r["omit"])
    # Recreate the primary bootstrap from integer totals and independent indices.
    rng=np.random.default_rng(271313)
    units=np.array([round(x["gated"]*8) for x in metrics],dtype=np.int64)
    parts=[units[rng.integers(n,size=(500,n))].sum(1)/(8*n) for _ in range(40)]
    need(np.allclose(np.quantile(np.concatenate(parts),[.025,.975]),full["gated"]["ci95"]),"bootstrap")
    need(all(abs(mean([z["gated"] for z in metrics if z["seed"]!=x["seed"]])-x["omit"])<1e-10
             for x in metrics),"leave one out")
    save(HERE/"per-deal.json",metrics)
    gate=full["gated"]
    supported=gate["ci95"][0]>0
    result=dict(n=n,disagreements=len(diff),changed=len(changed),positive_only=sum(r["gap"]>0 for r in diff),
                selection_ties=sum(r["gap"]==0 for r in diff),holdout=signs(diff),switched=signs(changed),
                full=full,conditional=disagreement,loo=[[q["seed"],q["omit"]] for q in (low,high)],
                swaps=n,rechecked=len(diff),moves=moves,trajectories=32*len(diff),collision=overlap,
                supported=supported,verification_seconds=monotonic()-t,detail_sha=digest(HERE/"per-deal.json"),
                lock=truth["lock"],truth_sha=digest(HERE/"holdout.json"))
    check(end)
    save(HERE/"report.json",result)
    print(json.dumps(result),flush=True)
    def fmt(m):
        return "%.4f [%.4f, %.4f]"%(m["mean"],*m["ci95"])
    decision="通过" if supported else "未通过"
    note(f"第十三轮{decision}。全量 {n} 副，对 deep 平均净分及 95% 区间，门槛 {fmt(gate)}，无门槛 {fmt(full['positive'])}，总是替代 {fmt(full['always'])}。分歧 {len(diff)} 副子集门槛 {fmt(disagreement['gated'])}。改选 {len(changed)} 副，无门槛改选 {result['positive_only']} 副。分歧中选择/留出平手 {result['selection_ties']}/{result['holdout']['ties']}，含平手方向一致 {result['holdout']['agree']}/{len(diff)}。改选留出正/平/负为 {result['switched']['pos']}/{result['switched']['ties']}/{result['switched']['neg']}。全量逐副留一 [{low['omit']:.5f},{high['omit']:.5f}]。留出 {truth['seconds']:.2f} 秒，筛选与双阶段共 {truth['total']:.2f} 秒。合法重放 {moves} 步，替换 {n} 副真实暗牌并复核分歧选择与抽样，独立复算区间及留一。证据 benchmarks/pp45_league/round13 下 report.json、per-deal.json、selection.jsonl、holdout.jsonl、lock.json。仅离线诊断，未修改双基准或历史结果。")


if __name__=="__main__":
    review(end_at(65))
