"""Deterministic paired matches. State transitions use the frozen PP referee."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import monotonic
import json
from pp45.arena import save
from pp45.engine import deal
from pp45.metrics import interval
from pp45.player import View
from .strategy import choose
from .value import DATA, BASE


def finish(s, a, b, seed, steps):
    return dict(seed=seed,players=[a,b],winner=s.winner,scores=list(s.scores),
                left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps)


def match(seed, a, b):
    s=deal(seed)
    steps=[]
    while s.winner is None:
        v=View.from_state(s)
        idx,mode=choose(v,(a,b)[s.turn])
        steps.append([idx,mode])
        s=s.play(v.actions[idx])
    return finish(s,a,b,seed,steps)


def pair(args):
    seed,a,b=args
    return [match(seed,a,b),match(seed,b,a)]


def describe(records, a, b):
    if len(records)%2 or not records:
        raise ValueError("Must have complete pairs")
    avg=[]
    wins=net=shut=opp_shut=bombs=opp_bombs=0
    excluded=[]
    modes=Counter()
    for first,second in zip(records[::2],records[1::2],strict=True):
        if first["seed"]!=second["seed"] or first["players"]!=[a,b] or second["players"]!=[b,a]:
            raise ValueError("Mismatched seats")
        value=0
        any_shut=False
        for seat,r in enumerate((first,second)):
            score=r["scores"][seat]
            wins+=r["winner"]==seat
            net+=score
            value+=score
            bombs+=r["bombs"][seat]
            opp_bombs+=r["bombs"][1-seat]
            shut+=r["left"][1-seat]==15
            opp_shut+=r["left"][seat]==15
            any_shut |= 15 in r["left"]
            modes.update(step[1] for step in r["steps"])
        avg.append(value/2)
        if not any_shut:
            excluded.append(value/2)
    n=len(records)
    return dict(players=[a,b],pairs=n//2,games=n,wins=wins,net=net,mean=net/n,
                ci95=interval(avg),win_pct=round(100*wins/n,2),
                wdl=[sum(x>0 for x in avg),avg.count(0),sum(x<0 for x in avg)],
                without_best=(sum(avg)-max(avg))/(len(avg)-1) if len(avg)>1 else None,
                without_shutouts=fmean(excluded) if excluded else None,
                non_shut_pairs=len(excluded),shutouts=[shut,opp_shut],bombs=[bombs,opp_bombs],
                modes=dict(modes))


def plan(a,b,seed,n):
    files=[*sorted((BASE/"pp45").glob("*.py")),*(BASE/"phase2"/f"{k}.py" for k in
        ["value","opponent","late","strategy","matches","train"]),
        *(DATA/f for f in ["value_1.json","value_2.json","opponent_model.json"])]
    if any(x.startswith(("v4","v5")) for x in (a,b)):
        files.append(BASE/"phase2/stronger.py")
    return dict(players=[a,b],seed=seed,deals=n,sha256={str(p.relative_to(BASE)):sha256(p.read_bytes()).hexdigest() for p in files})


def prepare(path, config):
    path.mkdir(parents=True,exist_ok=True)
    f=path/"plan.json"
    if f.exists():
        if json.loads(f.read_text())!=config:
            raise ValueError("Plan changed, use a new experiment directory")
    else:
        save(f,config)


def run(path,a,b,seed,n,workers):
    if min(n,workers)<1 or a==b:
        raise ValueError("Invalid match")
    prepare(path,plan(a,b,seed,n))
    start=monotonic()
    records=[]
    journal=path/"games.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            pair_rows=json.loads(line)
            if len(pair_rows)!=2 or pair_rows[0]["seed"]!=seed+len(records)//2:
                raise ValueError("Bad checkpoint")
            records.extend(pair_rows)
    with ProcessPoolExecutor(max_workers=workers) as pool,journal.open("a",encoding="utf-8") as out:
        args=((s,a,b) for s in range(seed+len(records)//2,seed+n))
        for rows in pool.map(pair,args,chunksize=2):
            out.write(json.dumps(rows,separators=(",",":"))+"\n")
            out.flush()
            records.extend(rows)
            if len(records)%40==0:
                print(path.name,len(records)//2,"pairs",round(monotonic()-start,2),"sec",flush=True)
    report=describe(records,a,b)
    save(path/"summary.json",report)
    print(report,flush=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    ap.add_argument("left")
    ap.add_argument("right")
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--deals",type=int,required=True)
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    run(args.directory,args.left,args.right,args.seed,args.deals,args.workers)


if __name__=="__main__":
    main()
