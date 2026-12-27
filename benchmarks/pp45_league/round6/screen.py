from features import *
from preflight import old_seeds, signature, WINDOWS
from time import process_time
import os


def select():
    t=monotonic()
    end=end_at(175)
    oracle=read(HERE/"oracle.json")
    if oracle["legal_rows"]!=256 or oracle["receipt"]["file"]!=digest(HERE/"pilot/turns.cjs"):
        raise ValueError("pilot")
    windows={k:range(v,v+CFG["scan_cap"]) for k,v in CFG["batches"].items()}
    seeds=set.union(*(set(v) for v in windows.values()))
    hands={signature(s) for s in seeds}
    _,groups=old_seeds()
    prior=set.union(*groups.values())
    for first,n in [*WINDOWS.values(),(980000001,128),(981000001,2048),(982000001,2048),(975600000,7694)]:
        prior.update(range(first,first+n))
    if len(hands)!=2*CFG["scan_cap"] or seeds&prior:
        raise ValueError("seed overlap")
    for i,s in enumerate(prior):
        if i%1024==0:
            check(end)
        if signature(s) in hands:
            raise ValueError("hand overlap")
    emit(HERE/"fresh.json",dict(prior=len(prior),seeds=len(seeds),overlap=0,seconds=monotonic()-t))
    player=Paired()
    chosen={k:[] for k in windows}
    with (HERE/"scan.jsonl").open("x") as out:
        for j in range(CFG["scan_cap"]):
            if all(len(v)==CFG["target"] for v in chosen.values()):
                break
            if j%24==0:
                print(j,[len(v) for v in chosen.values()],round(monotonic()-t,2),flush=True)
            for name,window in windows.items():
                check(end)
                if len(chosen[name])==CFG["target"]:
                    continue
                seed=window[j]
                v=View.from_state(deal(seed))
                lead=deep.choose(v)
                meta=player.opening(v)
                ids=[lead,meta["action"]]
                if lead not in meta["ids"]:
                    raise ValueError("different shortlist")
                print(json.dumps([name,seed,ids]),file=out,flush=True)
                if ids[0]!=ids[1]:
                    chosen[name].append(dict(seed=seed,ids=ids))
                    if len(chosen[name])==CFG["target"]:
                        build(name,chosen[name],CFG["worlds"],end)
    emit(HERE/"scan.json",dict(counts={k:len(v) for k,v in chosen.items()},sha=digest(HERE/"scan.jsonl"),
                               wall=monotonic()-t,cpu=process_time()))


if __name__=="__main__":
    select()
