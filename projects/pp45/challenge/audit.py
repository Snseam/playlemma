"""Standalone offline audit. Does not import a model, a native library or the network."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
from pp45.engine import deal
from pp45.arena import save
from .stats import stats,compare,verify
from .student import OUT, ROOT
from .confirm import PROTOCOL,BATCHES
from .secondary import PLAN,CASES,CONTRASTS
from .diagnostics import summarize

DEV=("dev5raw","dev5","dev5b","dev6equal","dev6","dev7")


def read(path):
    return json.loads(path.read_text())


def require(ok,tag):
    if not ok:raise ValueError(tag)


def live_pairs(path):
    games=read(path/"games.json")
    pairs=[]
    for i in range(0,len(games),2):
        pair=[]
        for seat,g in enumerate(games[i:i+2]):
            require(g["players"][seat]=="v7","live seat")
            pair.append(dict(seat=seat,first=deal(g["seed"]).turn,seed=g["seed"],left=g["left"],
                             bombs=g["bombs"],score=g["scores"][seat],winner=g["winner"],
                             steps=[a[0] for a in g["steps"]]))
        pairs.append(pair)
    return pairs


def opening_counts(pairs):
    counts=[Counter(),Counter()]
    different=0
    for a,b in pairs:
        s=deal(a["seed"])
        u,v=(a,b) if s.turn==0 else (b,a)
        x,y=u["steps"][0],v["steps"][0]
        counts[0][s.actions()[x].kind]+=1
        counts[1][s.actions()[y].kind]+=1
        different+=x!=y
    return dict(v7=dict(counts[0]),k8=dict(counts[1]),different=different)


def audit():
    require(read(OUT/"confirmation-plan.json")==PROTOCOL,"primary protocol")
    require(read(OUT/"secondary-plan.json")==json.loads(json.dumps(PLAN)),"secondary protocol")
    all_pairs={}
    evidence={}
    seen={}
    for name in (*BATCHES,*CASES,"live-v2",*DEV):
        path=OUT/name
        cfg=read(path/"plan.json")
        if name in BATCHES or name in CASES:
            require(cfg==(BATCHES|CASES)[name],name+" plan")
        for p,digest in cfg["sha256"].items():
            require(sha256((ROOT.parent/p).read_bytes()).hexdigest()==digest,p)
        if name=="live-v2":
            pairs=live_pairs(path)
            file=path/"games.json"
            target=read(path/"paired.json")
            require(cfg["seed"]==PROTOCOL["live"]["seed"] and cfg["deals"]==PROTOCOL["live"]["deals"],"codex")
        else:
            file=path/"games.jsonl"
            pairs=[json.loads(line) for line in file.read_text().splitlines()]
            target=read(path/"summary.json")
        n=cfg.get("n",cfg.get("deals"))
        require([r[0]["seed"] for r in pairs]==list(range(cfg["seed"],cfg["seed"]+n)),name+" seeds")
        label=("ablation" if name in ("equal8","full-128","flat-128","five-128","eight-flat")
               else "development" if name in DEV else name)
        for pair in pairs:
            seed=pair[0]["seed"]
            require(seen.setdefault(seed,label)==label,name+" leaked seed")
            require([x["seat"] for x in pair]==[0,1],name+" seat order")
        check=verify(pairs)
        result=stats(pairs)
        result["replay"]=check
        require(result==target,name+" summary")
        all_pairs[name]=pairs
        evidence[name]=dict(**check,file_sha256=sha256(file.read_bytes()).hexdigest(),
                            plan_sha256=sha256((path/"plan.json").read_bytes()).hexdigest())
        print(name,check["games"],check["actions"],flush=True)
    require(all(read(OUT/k/"summary.json")["passed"] for k in PROTOCOL["primary"]),"main test failed")
    ab=all_pairs["A"]+all_pairs["B"]
    require(stats(ab)==read(OUT/"aggregate.json"),"combined")
    require(stats(all_pairs["stress48"]+all_pairs["stress48b"])==read(OUT/"stress-aggregate.json"),"pressure")
    require({f"{x} vs {y}":compare(all_pairs[x],all_pairs[y]) for x,y in CONTRASTS}==read(OUT/"contrasts.json"),"ablations")
    rows=read(OUT/"opening.json")
    require(summarize(rows["rows"])==rows["summary"],"openings")
    raw=read(OUT/"pure.json")
    require(sha256((OUT/"pure.jsonl").read_bytes()).hexdigest()==raw["records_sha256"],"pure games")
    totals=Counter()
    for d in evidence.values():
        for key in ("games","actions","forced","model_or_policy_choices"):totals[key]+=d[key]
    return dict(checked=evidence,totals=dict(totals),unique_seeds=len(seen),
                primary_openings=opening_counts(ab),primary_passed=True)


def export():
    out=ROOT.parent/"phase2_reports"/"matches.csv"
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["分组","策略","对手","独立牌副数","局数","胜局","胜率","胜率95%下限","胜率95%上限","总净分","每局净分","净分95%下限","净分95%上限","去全关副场均","双方互胜副数","首种子"])
        for key in (*BATCHES,"live-v2",*CASES,*DEV):
            cfg=read(OUT/key/"plan.json")
            z=read(OUT/key/("paired.json" if key=="live-v2" else "summary.json"))
            name="V7" if key in ("A","B","stress48","stress48b","v2max","live-v2","full-128") else key
            rival=cfg.get("opponent","Codex Sol V2")
            w.writerow([key,name,"V2-max" if rival=="V2" else rival,z["deals"],z["games"],z["wins"],
                        z["win_rate"]["mean"],*z["win_rate"]["ci95"],z["total_net"],z["net"]["mean"],
                        *z["net"]["ci95"],z["without_shutouts"]["net"]["mean"],z["sign"]["split_pairs"],cfg["seed"]])


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    data=audit()
    path=OUT/"verified.json"
    if args.write:save(path,data);export()
    require(read(path)==data,"audit mismatch")
    print(data["totals"],data["primary_openings"],flush=True)
