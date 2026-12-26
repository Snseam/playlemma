"""Experiments after V7. No dynamic timeout or in-match changes."""
from argparse import ArgumentParser
import json
from hashlib import sha256
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from pp45.belief import sample_hands
from challenge.arena import freeze,results
from .generate import OUT,ROOT,PREVIOUS,CACHE
from .quick import decide


def rival(v,name):
    if name=="RF":
        from runfast.agent import choose
        return choose(v)
    from challenge.match import pick,native
    if name=="pure":
        q=native(v,(),True)[0]
        return max(range(len(q)),key=q.__getitem__)
    return pick(v,name)[0]


def pair(job):
    seed,cfg=job
    pair=[]
    for seat in [0,1]:
        s=deal(seed)
        first=s.turn
        steps=[]
        while s.winner is None:
            v=View.from_state(s)
            if len(v.actions)==1:i=0
            elif s.turn==seat:i=decide(v,**cfg["search"])
            else:i=rival(v,cfg["opponent"])
            steps.append(i)
            s=s.play(v.actions[i])
        pair.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,
                         score=s.scores[seat],left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps))
    return pair


def spec(start,n,enemy="K8",**kwargs):
    params=dict(file="v8-6.bin",worlds=36,top=3,prior=6.,bonus=1.,early=0,stage=0,cut=0.,light=True,extra=True)
    params.update(kwargs)
    files=["compact/"+k for k in ("policy.py","arena9.py","nine.py","light.cpp","quick.py","build9.py","accelerate.py","contest.py","fast.cpp","generate.py","build.py")]
    files+=["challenge/"+k for k in ("student.cpp","student.py","sim.cpp","stats.py","arena.py","model.py","match.py","rules.hpp","encode.hpp")]
    files+=["pp45/"+k for k in ("engine.py","player.py","belief.py","oracle.py","forecast.py")]
    files.append("compact_data/small-5.bin")
    if enemy=="RF":files+=["runfast/agent.py","runfast/infer.cpp","runfast/checkpoint.py"]
    files.append(("challenge_data/" if params["file"].startswith(("student","v6")) else "compact_data/")+params["file"])
    return dict(seed=start,n=n,opponent=enemy,search=params,
                sha256={k:sha256((ROOT.parent/k).read_bytes()).hexdigest() for k in files})


def run(name,cfg,workers=6):
    folder=OUT/name
    freeze(folder,cfg)
    journal=folder/"games.jsonl"
    done=len(journal.read_text().splitlines()) if journal.exists() else 0
    start=monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool,journal.open("a") as log:
        jobs=((cfg["seed"]+i,cfg) for i in range(done,cfg["n"]))
        for i,rows in enumerate(pool.map(pair,jobs,chunksize=8),done+1):
            log.write(json.dumps(rows,separators=(",",":"))+"\n")
            log.flush()
            if i%250==0:print(name,i,cfg["n"],round(monotonic()-start,2),flush=True)
    return results(folder,write=True)


def verify(name,rerun=0):
    folder=OUT/name
    cfg=json.loads((folder/"plan.json").read_text())
    rows=[json.loads(line) for line in (folder/"games.jsonl").read_text().splitlines()]
    if rerun:
        for i in sorted(set(round(j*(len(rows)-1)/max(1,rerun-1)) for j in range(rerun))):
            if pair((cfg["seed"]+i,cfg))!=rows[i]:raise ValueError("inference mismatch")
    return results(folder)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--params",default="{}")
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--deals",type=int,default=1500)
    ap.add_argument("--start",type=int,default=127100001)
    ap.add_argument("--rerun",type=int,default=0)
    a=ap.parse_args()
    if a.run:run(a.name,spec(a.start,a.deals,**json.loads(a.params)),a.workers)
    else:verify(a.name,a.rerun)
