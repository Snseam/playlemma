"""Search labels at visited decisions from a pool of frozen public-view policies."""
import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic
from pp45.arena import save
from pp45.belief import sample_hands
from pp45.engine import deal
from pp45.player import View
from challenge.student import Student,OUT as PREVIOUS

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/"compact_data"
CACHE=ROOT/"cache"
START=116000001
WIDTH=384+7
SNAPS=("v6-4.bin","student-8.bin","student-5.bin")


@lru_cache(maxsize=3)
def net(name):return Student(PREVIOUS/name)


def trajectory(seed):
    rng=Random(700321+seed)
    snapshot=rng.choices(SNAPS,weights=[55,30,15])[0]
    model=net(snapshot)
    s=deal(seed)
    pool=[[],[],[]]
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:i=0
        else:
            q=model.infer(v)[0]
            order=sorted(range(len(q)),key=lambda i:-q[i])
            i=next((j for j in order if v.actions[j].cards==v.hand),None)
            if i is None:
                i=order[0]
                if v.opp_n>=2:
                    kind=0 if not v.history else 1 if v.target is None else 2
                    wt=(1+.6*(len(v.hand)>=9)+.6*(v.actions[i].kind in ("plane","four","triple")))
                    pool[kind].append((v,wt))
                if rng.random()<.16:i=rng.choice(order[:5])
        s=s.play(v.actions[i])
    # At most one decision from each stratum. Independent thinnings avoid
    # overrepresenting the initial lead and forced low-value decisions.
    chosen=[]
    for group,prob in zip(pool,[.55,.95,.90]):
        if group and rng.random()<prob:chosen.append(rng.choices([x[0] for x in group],[x[1] for x in group])[0])
    out=array.array("f")
    stats=Counter({snapshot:1})
    for v in chosen:
        q=model.infer(v)[0]
        order=sorted(range(len(q)),key=lambda i:-q[i])
        shortlist=order[:8]
        if len(order)>8:
            shortlist.extend(rng.sample(order[8:],min(2,len(order)-8)))
        u=replace(v,actions=tuple(v.actions[j] for j in shortlist))
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,64)
        if len(hh)<64:continue
        _,rows,feat=model.infer(u,hh,len(shortlist),True)
        x=bytes(feat)
        vals=[]
        for i in range(len(shortlist)):
            scores,signs=rows[i]
            a,b=fmean(scores),fmean(signs)
            val=a+3*b
            vals.append(val)
            out.extend([len(shortlist),q[shortlist[i]],a,b,len(v.hand),int(bool(v.history)),i])
            out.frombytes(x[i*1536:(i+1)*1536])
        stats["groups"]+=1
        stats["early"]+=len(v.hand)>=9
        stats["lead"]+=v.target is None
        stats["relead"]+=bool(v.history) and v.target is None
        stats["changed"]+=max(vals)>vals[0]+.01
        stats["outside5"]+=max(vals)>max(vals[:5])+.01
        stats["extra"]+=max(vals)>max(vals[:8])+.01
    return out.tobytes(),stats


def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--deals",type=int,default=24000)
    a=ap.parse_args()
    CACHE.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    path=CACHE/"search.bin"
    counts=Counter()
    digest=sha256()
    t=monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool,path.open("wb") as f:
        for j,(data,stats) in enumerate(pool.map(trajectory,range(START,START+a.deals),chunksize=20),1):
            f.write(data);digest.update(data);counts.update(stats)
            if j==a.deals*9//10:
                split=f.tell()//(4*WIDTH)
                training=dict(counts)
            if j%1000==0:print(j,counts['groups'],round(monotonic()-t,2),flush=True)
    report=dict(start=START,deals=a.deals,split_deals=a.deals*9//10,training=training,all=dict(counts),
                split_row=split,rows=path.stat().st_size//(4*WIDTH),worlds=64,sha256=digest.hexdigest(),
                snapshots={key:sha256((PREVIOUS/key).read_bytes()).hexdigest() for key in SNAPS})
    save(OUT/"generate.json",report)
    print(report)


if __name__=="__main__":main()
