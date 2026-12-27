"""Public-only PP45 disagreement-risk features. No deal ids or outcomes in Node jobs."""
from pathlib import Path
import json, sys
from random import Random
from time import monotonic
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round2"))
from preflight import end_at, read
from run import check, digest, View, deal, deep
from research.pp45_league.paired import Paired
from pp45.engine import legal, DECK, show, remove, parse, PASS, State

CFG=read(HERE/"plan.json")
if digest(HERE/"plan.json")!="8c59ffe07e845ce405ef1f300ba5338e7accfc7a80c5f9f4e5b1c5c1f2018d8b":
    raise ValueError("Registration changed")


def emit(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj,separators=(",",":")),file=f)


def runner():
    file=HERE.parent/"round4/pilot/risk.cjs"
    if digest(file)!="e81218d68cda0c27dbac06f4b54b06056886009232b0e6d5e26f5ea3b05fc0c1":
        raise ValueError("Unrecognized guard")
    s=file.read_text()
    return (s[:s.index("function trial")] + (HERE/"kernel.js").read_text()+s[s.index("function guard"):]).encode()


def public(view,ids,n,end):
    if (not isinstance(view,View) or view.history or len(view.hand)!=15 or view.opp_n!=15 or
            len(ids)!=2 or len(set(ids))!=2 or any(type(i)!=int or not 0<=i<len(view.actions) for i in ids)):
        raise ValueError("Expected a public two-lead opening")
    pool=remove(DECK,view.hand)
    rng=Random("pp45-risk6-v1/"+show(view.hand))
    rows=[]
    for _ in range(n):
        check(end)
        h=tuple(sorted(rng.sample(pool,15)))
        rests=[]
        for i in ids:
            m=view.actions[i]
            replies=legal(h,15-len(m.cards),m)
            if not replies:
                raise ValueError("Terminal opener")
            rests.append([show(remove(h,a.cards)) for a in replies])
        rows.append(dict(hand=show(h),rests=rests))
    return rows


def pilot():
    old=HERE.parent/"round3/bias.jsonl"
    if digest(old)!="9a8baf4acef1bf651db03885fee13e01b562bf09027a57d349b5bc28387c6c75":
        raise ValueError("pilot manifest mismatch")
    return [dict(seed=x["seed"],ids=x["ids"]) for x in map(json.loads,old.read_text().splitlines()[:16])]


def build(name,items,n,end):
    t=monotonic()
    folder=HERE/name
    rows=[]
    for q in items:
        v=View.from_state(deal(q["seed"]))
        rows.extend(public(v,q["ids"],n,end))
    if name=="pilot":
        for h in ("333","3334","33345","333344","3333456","333444","3334445","33344456",
                  "333444567","3334445678","333444555","3333444455","334455","TJQKA","JQKA2",
                  "333555","3333444","333444555666777","3333",""):
            parse(h)
            rows.append(dict(hand=h,rests=[[h],[h]]))
    folder.mkdir()
    emit(folder/"selection.json",items)
    emit(folder/"jobs.json",rows)
    (folder/"turns.cjs").write_bytes(runner())
    meta=dict(rows=len(rows),hands=n*len(items),count=len(items),worlds=n,seconds=monotonic()-t,
              hashes={k:digest(folder/k) for k in ("selection.json","jobs.json","turns.cjs")})
    emit(folder/"input.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    build("pilot",pilot(),CFG["pilot_worlds"],end_at(25))
