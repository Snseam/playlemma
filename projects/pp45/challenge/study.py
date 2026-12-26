"""Freeze and replay paired comparisons for a strategy with belief updates."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import monotonic
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from .agent import Agent
from .arena import freeze, definition, results
from .student import OUT, ROOT


def spec(start,n,enemy="K8",file="v6-4.bin",worlds=128,top=8,bonus=3.,prior=3.,
         temp=.052,length=3,power=.60,late=True):
    s=definition(start,n,file,enemy,worlds,top,bonus,prior)
    s["search"].update(temp=temp,length=length,power=power,late=late)
    for k in ("challenge/agent.py","challenge/posterior.cpp","challenge/study.py","phase2/late.py","pp45/forecast.py"):
        s["sha256"][k]=sha256((ROOT.parent/k).read_bytes()).hexdigest()
    return s


@lru_cache(maxsize=3)
def load(file):
    return Agent(OUT/file)


def pair(job):
    from .match import pick
    seed,cfg=job
    rows=[]
    for seat in (0,1):
        s=deal(seed)
        first=s.turn
        steps=[]
        while s.winner is None:
            v=View.from_state(s)
            if len(v.actions)==1:idx=0
            elif seat==s.turn:idx=load(cfg["weights"]).choose(v,**cfg["search"])
            else:idx=pick(v,cfg["opponent"])[0]
            steps.append(idx)
            s=s.play(v.actions[idx])
        rows.append(dict(seed=seed,seat=seat,first=first,steps=steps,winner=s.winner,
                         score=s.scores[seat],bombs=list(s.bombs),left=list(map(len,s.hands))))
    return rows


def run(name,cfg,workers=6):
    folder=OUT/name
    freeze(folder,cfg)
    journal=folder/"games.jsonl"
    done=len(journal.read_text().splitlines()) if journal.exists() else 0
    start=monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool,journal.open("a") as log:
        jobs=((cfg["seed"]+i,cfg) for i in range(done,cfg["n"]))
        for i,rows in enumerate(pool.map(pair,jobs,chunksize=5),done+1):
            log.write(json.dumps(rows,separators=(",",":"))+"\n")
            log.flush()
            if i%100==0:print(name,i,cfg["n"],round(monotonic()-start,2),flush=True)
    return results(folder,write=True)


def verify(name,rerun=3):
    folder=OUT/name
    cfg=json.loads((folder/"plan.json").read_text())
    rows=[json.loads(line) for line in (folder/"games.jsonl").read_text().splitlines()]
    if rerun:
        for i in range(0,len(rows),max(len(rows)//rerun,1)):
            if pair((cfg["seed"]+i,cfg))!=rows[i]:raise ValueError("decision mismatch")
    return results(folder)


if __name__=="__main__":
    run("dev7",spec(8000001,900))
