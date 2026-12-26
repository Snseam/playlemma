"""Paired PP45 runs with an independent network and a frozen benchmark."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from .student import Student, OUT, ROOT
from .stats import stats, verify


@lru_cache(maxsize=3)
def load(file):
    return Student(OUT/file)


def game(seed, seat, spec):
    from .match import pick
    s=deal(seed)
    first=s.turn
    steps=[]
    while s.winner is None:
        view=View.from_state(s)
        if len(view.actions)==1:
            idx=0
        elif s.turn==seat:
            idx=load(spec["weights"]).choose(view,**spec["search"])
        else:
            idx=pick(view,spec["opponent"])[0]
        steps.append(idx)
        s=s.play(view.actions[idx])
    return dict(seed=seed,seat=seat,first=first,steps=steps,winner=s.winner,score=s.scores[seat],
                bombs=list(s.bombs),left=list(map(len,s.hands)))


def pair(job):
    seed,spec=job
    return [game(seed,seat,spec) for seat in (0,1)]


def definition(seed,n,weights,enemy,worlds,top,bonus,prior):
    files=[OUT/weights,*[ROOT/f for f in ("student.py","student.cpp","match.py","model.py",
             "sim.cpp","encode.hpp","rules.hpp","arena.py","stats.py")],
             *[ROOT.parent/"pp45"/f for f in ("engine.py","belief.py","oracle.py","player.py")]]
    return dict(seed=seed,n=n,weights=weights,opponent=enemy,
                search=dict(worlds=worlds,top=top,bonus=bonus,prior=prior),
                sha256={str(p.relative_to(ROOT.parent)):sha256(p.read_bytes()).hexdigest() for p in files},
                teacher_sha256="dd11df77382d07a45c7ff7c7c696ed3690dec8fb71f7596b750828523228823d")


def freeze(path,spec):
    path.mkdir(exist_ok=True,parents=True)
    f=path/"plan.json"
    if f.exists():
        if json.loads(f.read_text())!=spec:
            raise ValueError("Cannot overwrite a different protocol")
    else:
        save(f,spec)


def results(folder,write=False,rerun=0):
    plan=json.loads((folder/"plan.json").read_text())
    pairs=[json.loads(l) for l in (folder/"games.jsonl").read_text().splitlines()]
    if len(pairs)!=plan["n"] or any(r[0]["seed"]!=plan["seed"]+i for i,r in enumerate(pairs)):
        raise ValueError("Unexpected seed range")
    for k,h in plan["sha256"].items():
        if sha256((ROOT.parent/k).read_bytes()).hexdigest()!=h:
            raise ValueError("Modified experiment input "+k)
    if rerun:
        for i in range(0,len(pairs),max(len(pairs)//rerun,1)):
            if pair((plan["seed"]+i,plan))!=pairs[i]:
                raise ValueError("Decision replay mismatch")
    check=verify(pairs)
    r=stats(pairs)
    r["replay"]=check
    report=folder/"summary.json"
    if write:
        save(report,r)
    if r!=json.loads(report.read_text()):
        raise ValueError("Statistics changed")
    print(folder.name,"games",r["games"],"win",r["win_rate"],"net",r["net"],"passed",r["passed"],flush=True)
    return r


def run(folder,spec,workers):
    freeze(folder,spec)
    journal=folder/"games.jsonl"
    done=len(journal.read_text().splitlines()) if journal.exists() else 0
    start=monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool,journal.open("a") as log:
        jobs=((spec["seed"]+i,spec) for i in range(done,spec["n"]))
        for i,rows in enumerate(pool.map(pair,jobs,chunksize=4),done+1):
            log.write(json.dumps(rows,separators=(",",":"))+"\n")
            log.flush()
            if i%100==0:print(folder.name,i,spec["n"],round(monotonic()-start,2),flush=True)
    return results(folder,write=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--weights",default="student-8.bin")
    ap.add_argument("--opponent",choices=["K0","K8","K48","V2"],default="K8")
    ap.add_argument("--start",type=int,default=8000001)
    ap.add_argument("--deals",type=int,default=500)
    ap.add_argument("--worlds",type=int,default=64)
    ap.add_argument("--top",type=int,default=7)
    ap.add_argument("--bonus",type=float,default=5.)
    ap.add_argument("--prior",type=float,default=6.)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--rerun",type=int,default=0)
    args=ap.parse_args()
    if min(args.deals,args.top,args.workers)<=0 or args.worlds<0:
        ap.error("Invalid positive integer option")
    if args.run:
        spec=definition(args.start,args.deals,args.weights,args.opponent,args.worlds,args.top,args.bonus,args.prior)
        run(OUT/args.name,spec,args.workers)
    else:
        results(OUT/args.name,rerun=args.rerun)


if __name__=="__main__":
    main()
