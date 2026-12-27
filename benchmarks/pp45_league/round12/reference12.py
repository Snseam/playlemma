"""Sealed public-view replication of the two original, frozen opening leads."""
import sys
import json
from pathlib import Path
from time import time, monotonic, process_time
from random import Random
from hashlib import sha256
import os

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"round11"
sys.path.insert(0,str(OLD))
from deep11 import (read,save,digest,locked,check,end_at,need,lines,View,State,deal,DECK,remove,
                    show,validate,world,deep,continuation,references)

PLAN_HASH="6d7c35934a412a52474c256033fec376f363c75be6f8a2a19f8f787277db7ead"
need(digest(HERE/"plan.json")==PLAN_HASH,"plan changed")
P=read(HERE/"plan.json")
N=P["n"]
PILOT=P["pilot_per_group"]


def seal(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def inputs(end):
    for name,fingerprint in P["source"].items():
        need(digest(OLD/name)==fingerprint,"round11 "+name)
    truth=read(OLD/"truth.json")
    report=read(OLD/"report.json")
    need(truth["lock"]==P["source"]["lock.json"] and truth["code"]==digest(OLD/"deep11.py"),"old deep code")
    need(report["truth"]==P["source"]["truth.json"] and report["plan"]==P["source"]["plan.json"],"old report")
    raw=locked(end)
    out={}
    for k in ("a","b"):
        need(len(raw[k])==N and digest(OLD/k/"deep.jsonl")==truth["hashes"][k],"original reference")
        need(digest(OLD/k/"per-deal.json")==report["batches"][k]["per_deal"],"old diagnostics")
        out[k]=[dict(seed=r["seed"],ids=r["ids"]) for r in raw[k]]
    return out


def sample(v):
    validate(v)
    rng=Random(P["domain"]+show(v.hand))
    pool=remove(DECK,v.hand)
    need(len(pool)==30,"stock")
    return [tuple(sorted(rng.sample(pool,15))) for _ in range(P["hands"])]


def swapped(s):
    v=View.from_state(s)
    rng=Random("pp45.r12/audit-only/"+show(v.hand))
    stock=remove(DECK,v.hand)
    h=tuple(sorted(rng.sample(stock,15)))
    need(h!=s.hands[1-v.seat],"distinct replacement")
    return View.from_state(world(v,h))


def manifest(end):
    data=inputs(end)
    records={}
    for k,rows in data.items():
        records[k]=[]
        for q in rows:
            check(end)
            s=deal(q["seed"])
            v=View.from_state(s)
            alt=swapped(s)
            hands=sample(v)
            need(v==alt and sample(alt)==hands and references(v)==references(alt),"hidden substitution")
            need(hands!=references(v),"duplicate stream")
            need(len(set(q["ids"]))==2 and all(0<=i<len(v.actions) for i in q["ids"]),"candidate")
            records[k].append(q|dict(old=seal(references(v)),new=seal(hands)))
    need(len({r["new"] for a in records.values() for r in a})==2*N,"duplicate public draw stream")
    return dict(plan=PLAN_HASH,code=digest(Path(__file__)),domain=P["domain"],records=records)


def checked(end):
    lock=read(HERE/"lock.json")
    need(lock==manifest(end),"input seal")
    return lock["records"]


def stage(phase):
    t,c=monotonic(),process_time()
    pilot=phase=="pilot"
    end=end_at(95 if pilot else 565)
    if pilot:
        save(HERE/"lock.json",manifest(end))
    else:
        need(float(os.environ["PP45_BATCH_END"])-time()>=500,"pilot only: insufficient time")
        validate_stage("pilot")
    records=checked(end)
    if pilot:
        s=deal(records["a"][0]["seed"])
        for fn in (sample,deep.choose):
            try:
                fn(s)
            except ValueError:
                pass
            else:
                raise AssertionError("full state accepted")
    start,last=(0,PILOT) if pilot else (PILOT,N)
    lock=digest(HERE/"lock.json")
    steps=0
    with (HERE/(phase+".jsonl")).open("x") as f:
        for j in range(start,last):
            for k in ("a","b"):
                check(end)
                q=records[k][j]
                v=View.from_state(deal(q["seed"]))
                hands=sample(v)
                need(seal(hands)==q["new"],"stream drift")
                labels=[]
                before=monotonic()
                for h in hands:
                    s=world(v,h)
                    pair=[]
                    for i in q["ids"]:
                        result=continuation(s,i,end)
                        need(continuation(s,i,end,result["steps"])==result,"replay mismatch")
                        steps+=len(result["steps"])
                        pair.append(result)
                    labels.append(pair)
                print(json.dumps(dict(group=k,index=j,seed=q["seed"],labels=labels,seconds=monotonic()-before),
                                 separators=(",",":")),file=f,flush=True)
            if pilot or (j+1)%4==0:
                print(j+1,round(monotonic()-t,2),flush=True)
    need(checked(end)==records and digest(HERE/"lock.json")==lock,"input drift")
    stats=dict(lock=lock,sha=digest(HERE/(phase+".jsonl")),start=start,end=last,steps=steps,
               trajectories=(last-start)*2*P["hands"]*2,seconds=monotonic()-t,cpu=process_time()-c)
    save(HERE/(phase+".json"),stats)
    print(stats,flush=True)


def validate_stage(phase):
    res=read(HERE/(phase+".json"))
    need(res["lock"]==digest(HERE/"lock.json") and res["sha"]==digest(HERE/(phase+".jsonl")),"stage seal")
    rows=lines(HERE/(phase+".jsonl"))
    first,last=(0,PILOT) if phase=="pilot" else (PILOT,N)
    need([(x["index"],x["group"]) for x in rows]==[(i,k) for i in range(first,last) for k in ("a","b")],"order")
    need(all(len(x["labels"])==P["hands"] and all(len(z)==2 for z in x["labels"]) for x in rows),"completeness")
    return rows


if __name__=="__main__":
    need(sys.argv[1:] in (["pilot"],["main"]),"stage")
    stage(sys.argv[1])
