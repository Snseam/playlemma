"""Re-use the first-phase V2 prompts and second-phase audited match loop."""
import argparse
from hashlib import sha256
import json
from unittest.mock import patch
from pp45.arena import save,Player
from pp45.engine import deal
from phase2 import live
from .lock9 import BATCHES, choose
from .generate import OUT,ROOT
from challenge.stats import verify,stats

ORIGINAL=live.config
FOLDER=OUT/"v9-sol"


def policy(job):
    v,agent=job
    if agent!="v9":raise ValueError(agent)
    return choose(v),"v9"


def config(*args):
    d=ORIGINAL(*args)
    d["sha256"].update(BATCHES["v9-A"]["sha256"])
    d["sha256"]["compact/live9.py"]=sha256((ROOT/"live9.py").read_bytes()).hexdigest()
    d["sha256"]["compact/lock9.py"]=sha256((ROOT/"lock9.py").read_bytes()).hexdigest()
    d["search"]=BATCHES["v9-A"]["search"]
    return d


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--fast",action="store_true")
    args=ap.parse_args()
    if args.run and args.fast:ap.error("fast mode is for replay only")
    d=dict(model="sol/v2/low",seed=138891001,deals=128,batch=16)
    with patch.object(live,"_policy",policy),patch.object(live,"config",config):
        report=live.play(FOLDER,"v9",Player.parse(d["model"]),d["seed"],d["deals"],d["batch"],2,
                         run=args.run,fast=args.fast)
    data=json.loads((FOLDER/"games.json").read_text())
    pairs=[]
    for i in range(0,len(data),2):
        rows=[]
        for seat,g in enumerate(data[i:i+2]):
            rows.append(dict(seat=seat,first=deal(g["seed"]).turn,seed=g["seed"],left=g["left"],
                             bombs=g["bombs"],score=g["scores"][seat],winner=g["winner"],
                             steps=[a[0] for a in g["steps"]]))
        pairs.append(rows)
    check=verify(pairs)
    r=stats(pairs)
    if r["wins"]!=report["wins"] or r["total_net"]!=report["net"]:raise ValueError("Totals")
    r["replay"]=check
    path=FOLDER/"paired.json"
    if args.run:save(path,r)
    if json.loads(path.read_text())!=r:raise ValueError("Statistics mismatch")
    print("net",r["net"],"win",r["win_rate"])


if __name__=="__main__":
    main()
