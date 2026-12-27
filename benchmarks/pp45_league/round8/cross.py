"""Fixed V12 e7 against e11 on the simulated responder's own public view."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round7"))
import flip as old
from flip import (read, digest, check, need, init, games, validate, View, deal, Paired, deep,
                  process_time, monotonic, json, save, end_at, referee_e11, summarize)
from research.pp45_league.opening import CFG
HERE=Path(__file__).resolve().parent
PLAN=read(HERE/"plan.json")
need(digest(HERE/"plan.json")=="b5ec7e86fe0a7c7131de26f6cfbd2fb7b3ab1e3738fe0fbbbe8a3c11d64d0540","plan")
need(digest(old.HERE/"flip.py")=="50b330b821f50f08cef9e58fe9009885f3dfc746c31d56927a5bb33033eaac9e","control")
need(CFG["root"]=="v12_data/imit/e7.bin" and CFG["roller"]=="v12_data/roller/e11.bin","frozen nets")


def choose(rv,p):
    need(isinstance(rv,View) and len(rv.history)==1 and rv.target is not None,"reply view")
    if len(rv.actions)==1:
        return [0,0],0
    finish=next((i for i,a in enumerate(rv.actions) if a.cards==rv.hand),None)
    if finish is not None:
        return [finish,finish],0
    quick=p.roller.values(rv)
    root=p.root.infer(rv,(),0)[0]
    return [max(range(len(q)),key=q.__getitem__) for q in (quick,root)],1


def feature(v,ids,n,p,end,audit=False):
    validate(v)
    need(len(ids)==2 and len(set(ids))==2 and all(type(i)==int and 0<=i<len(v.actions) for i in ids),"opening")
    init(p)
    trace=[]
    for s in games(v,n):
        check(end)
        need(View.from_state(s)==v,"visible cards")
        group=[]
        for i in ids:
            after=s.play(v.actions[i])
            rv=View.from_state(after)
            pair,calls=choose(rv,p)
            outcomes=[[a[0],b[0]] for a,b in p.roller.evaluate(rv,pair,[after.hands[v.seat]])]
            need(pair[0]!=pair[1] or outcomes[0]==outcomes[1],"duplicate mismatch")
            need(all(b in (-1,1) for _,b in outcomes),"incomplete")
            if audit:
                if calls:
                    need(pair==[q.index(max(q)) for q in (p.roller.values(rv),p.root.infer(rv,(),0)[0])],"argmax")
                for a,x in zip(pair,outcomes,strict=True):
                    need(referee_e11(after,a,p,end)[0]==x,"branch")
                native=p.roller.evaluate(v,[i],[s.hands[1-v.seat]])[0]
                need([-native[0][0],-native[1][0]]==outcomes[0],"standard e11")
            group.append([pair,calls,outcomes])
        trace.append(group)
    return summarize(trace)|dict(trace=trace,root_calls=sum(z[1] for g in trace for z in g))


def paired_feature(v,ids,n,p,end,audit=False):
    new=feature(v,ids,n,p,end,audit)
    ref=old.feature(v,ids,n,p,end,audit)
    return new|dict(control=ref)


def pilot():
    t=monotonic()
    end=end_at(60)
    path=HERE.parent/"round6/pilot/selection.json"
    need(digest(path)=="92b8efa51d02fc3012d9162b6332d3ec3501cefaa36a780c8a507b9e05a22185","pilot ids")
    p=Paired()
    rows=[]
    durations=[0.,0.]
    for q in read(path):
        s=deal(q["seed"])
        v=View.from_state(s)
        start=monotonic()
        r=feature(v,q["ids"],8,p,end)
        durations[0]+=monotonic()-start
        start=monotonic()
        r["control"]=old.feature(v,q["ids"],8,p,end)
        durations[1]+=monotonic()-start
        alt=next(g for g in games(v,8) if g.hands[1-v.seat]!=s.hands[1-v.seat])
        need(paired_feature(View.from_state(alt),q["ids"],8,p,end,True)==r,"substitution")
        rows.append(q|r)
    try:
        feature(s,[0,1],8,p,end)
    except ValueError:
        pass
    else:
        raise ValueError("state leakage")
    save(HERE/"pilot-traces.json",rows)
    result=dict(deals=len(rows),sets=256,continuations_checked=512,control_checked=512,hidden_changes=16,
                root_calls=sum(r["root_calls"] for r in rows),different=sum(sum(r["eligible"]) for r in rows),
                flipped=sum(sum(r["flips"]) for r in rows),times=durations,estimated_pair_s=sum(durations)*64,
                seconds=monotonic()-t,sha=digest(HERE/"pilot-traces.json"),code=digest(Path(__file__)),
                root_sha=CFG["sha256"],roller_sha=CFG["roller_sha"])
    save(HERE/"pilot.json",result)
    print(result)


if __name__=="__main__":
    pilot()
