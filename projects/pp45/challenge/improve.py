"""Collect policy-improvement targets under the frozen student. No teacher code."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import array
from hashlib import sha256
import json
import random
from statistics import fmean
from time import monotonic

from pp45.belief import sample_hands
from pp45.engine import deal
from pp45.player import View
from .student import Student, ROOT, OUT

CACHE=ROOT/"cache"
START=8103001
BASE="student-8.bin"
WIDTH=384
FMT=WIDTH+5


@lru_cache(maxsize=1)
def net():
    return Student(OUT/BASE)


def trajectory(job):
    seed,worlds,top=job
    model=net()
    rng=random.Random(seed*317)
    s=deal(seed)
    lead,follow=[],[]
    while s.winner is None:
        v=View.from_state(s)
        i=model.choose(v,worlds=0)
        if len(v.actions)>1 and v.opp_n>=2 and not any(m.cards==v.hand for m in v.actions):
            if v.target is None:
                lead.append(v)
            else:
                follow.append(v)
            if rng.random()<.10:
                i=rng.randrange(len(v.actions))
        s=s.play(v.actions[i])
    # Each deal can contribute one lead and one response. Oversample early
    # decisions and non-opening leads to train the second move.
    result=array.array('f')
    for group in (lead,follow):
        if not group:continue
        v=rng.choices(group,weights=[(1+.60*(len(w.hand)>=9))*(1+.70*bool(w.history)) for w in group])[0]
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if len(hh)<worlds:continue
        q,rows,x=model.infer(v,hh,top,True)
        for i,(scores,signs) in rows.items():
            result.extend([len(rows),q[i],fmean(scores),fmean(signs),len(v.hand)])
            result.frombytes(bytes(x)[i*4*WIDTH:(i+1)*4*WIDTH])
    return result.tobytes()


def collect(n,worlds,top,workers):
    start=monotonic()
    sha=sha256()
    path=CACHE/"improvement.bin"
    with path.open("wb") as f,ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=((s,worlds,top) for s in range(START,START+n))
        for i,data in enumerate(pool.map(trajectory,jobs,chunksize=18),1):
            f.write(data)
            sha.update(data)
            if i%2000==0:print(i,round(monotonic()-start,1),flush=True)
            if i==n*9//10:split=f.tell()//(4*FMT)
    summary=dict(start=START,deals=n,worlds=worlds,top=top,baseline=BASE,
                 baseline_sha256=sha256((OUT/BASE).read_bytes()).hexdigest(),
                 validation_from=START+n*9//10,split_row=split,sha256=sha.hexdigest(),
                 total_rows=path.stat().st_size//(4*FMT))
    (OUT/"improvement.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--deals",type=int,default=18000)
    ap.add_argument("--worlds",type=int,default=32)
    ap.add_argument("--top",type=int,default=7)
    ap.add_argument("--workers",type=int,default=6)
    a=ap.parse_args()
    collect(a.deals,a.worlds,a.top,a.workers)
