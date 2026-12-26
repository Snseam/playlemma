"""Strict network-only comparison on 1,500 legacy development deals. No shortcuts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from phase2.value import predictions
from pp45.arena import save
from pp45.engine import deal
from pp45.player import View
from .student import Student,OUT
from .stats import stats,compare,verify

NAMES=("net2","student-8.bin","v6-4.bin")
START=71981001
N=1500


@lru_cache(maxsize=2)
def model(name):return Student(OUT/name)


def scores(v,name):
    if name=="net2":return predictions(v.hand,v.opp_n,v.target,2)
    return model(name).infer(v,(),5)[0]


def game(seed,seat,name):
    from .match import native
    s=deal(seed)
    first=s.turn
    steps=[]
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:i=0
        else:
            q=scores(v,name) if s.turn==seat else native(v,(),True)[0]
            i=max(range(len(q)),key=q.__getitem__)
        steps.append(i)
        s=s.play(v.actions[i])
    return dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],
                left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps)


def entry(seed):
    from .match import native
    v=View.from_state(deal(seed))
    ours={}
    k=native(v,(),True)[0]
    preferred=max(range(len(k)),key=k.__getitem__)
    for name in NAMES:
        q=scores(v,name)
        order=sorted(range(len(q)),key=lambda j:-q[j])
        ours[name]=dict(games=[game(seed,s,name) for s in (0,1)],
            rank=order.index(preferred)+1,single=v.actions[order[0]].kind=="single")
    return dict(groups=ours,seed=seed,single=v.actions[preferred].kind=="single")


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--workers",type=int,default=3)
    a=ap.parse_args()
    path=OUT/"pure.jsonl"
    if a.run:
        with ProcessPoolExecutor(a.workers) as pool,path.open("w") as log:
            for r in pool.map(entry,range(START,START+N),chunksize=10):
                log.write(json.dumps(r,separators=(",",":"))+"\n")
    data=[json.loads(line) for line in path.read_text().splitlines()]
    if [r["seed"] for r in data]!=list(range(START,START+N)):raise ValueError("Wrong schedule")
    report=dict(teacher_open_singles=sum(r["single"] for r in data),
                unit="legacy development comparisons, pure argmax policies",
                records_sha256=sha256(path.read_bytes()).hexdigest(),results={})
    base=None
    for name in NAMES:
        rows=[r["groups"][name] for r in data]
        games=[r["games"] for r in rows]
        if any(row[0]["seed"]!=START+i for i,row in enumerate(games)):raise ValueError("seed mismatch")
        report["results"][name]=result=dict(top1=sum(z["rank"]==1 for z in rows),
                    top5=sum(z["rank"]<=5 for z in rows),singles=sum(z["single"] for z in rows),
                    stats=stats(games),replay=verify(games))
        if base is not None:result["paired_vs_net2"]=compare(games,base)
        else:base=games
        print(name,result["top1"],result["top5"],result["singles"],result["stats"]["win_rate"],result["stats"]["net"],flush=True)
    dst=OUT/"pure.json"
    if a.run:save(dst,report)
    if report!=json.loads(dst.read_text()):raise ValueError("Report mismatch")


if __name__=="__main__":main()
