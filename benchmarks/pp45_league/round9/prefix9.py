"""Only the referee owns the synthetic world. Each decision receives a seat-local View."""
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round7"))
from flip import (need, init, View, State, DECK, remove, show, validate, Paired, deep, save,
                  monotonic, process_time, json, read, check, end_at, digest, deal, continuation)
from research.pp45_league.opening import CFG

HERE=Path(__file__).resolve().parent
need(CFG["root"]=="v12_data/imit/e7.bin" and CFG["roller"]=="v12_data/roller/e11.bin","nets")


def worlds(v,n):
    validate(v)
    stock=remove(DECK,v.hand)
    rng=Random("pp45-r9-v1/"+show(v.hand))
    for _ in range(n):
        opp=tuple(sorted(rng.sample(stock,15)))
        yield State((v.hand,opp) if not v.seat else (opp,v.hand),v.seat)


def decision(v,p,root):
    need(isinstance(v,View) and v.actions,"view only")
    if len(v.actions)==1:
        return 0
    terminal=next((j for j,m in enumerate(v.actions) if m.cards==v.hand),None)
    if terminal is not None:
        return terminal
    q=p.root.infer(v,(),0)[0] if root else p.roller.values(v)
    return max(range(len(q)),key=q.__getitem__)


def fast(s,lead,p,end):
    # Execute e7 for the first three non-forced decisions *after* the fixed
    # opener. Pass its third choice to the native e11 kernel as a forced move.
    start=s.turn
    s=s.play(s.actions()[lead])
    prefix=[]
    n=0
    while s.winner is None:
        check(end)
        v=View.from_state(s)
        i=decision(v,p,True)
        n+=int(len(v.actions)>1)
        prefix.append(i)
        if n==3:
            (net,sgn),=p.roller.evaluate(v,[i],[s.hands[1-v.seat]])
            sign=1 if s.turn==start else -1
            already=10*(s.bombs[start]-s.bombs[1-start])
            need(sgn[0] in (-1,1),"winner")
            return [already+sign*net[0],int(sign*sgn[0]>0),prefix,n]
        s=s.play(v.actions[i])
    return [s.scores[start],int(s.winner==start),prefix,n]


def slow(s,lead,p,end,limit):
    # Independent chronological implementation; all scoring is by the original referee.
    start=s.turn
    steps=[]
    left=limit
    while s.winner is None:
        check(end)
        v=View.from_state(s)
        if not steps:
            i=lead
        elif len(v.actions)==1:
            i=0
        else:
            win=[k for k,m in enumerate(v.actions) if len(m.cards)==len(v.hand)]
            if win:
                i=win[0]
            else:
                q=p.root.infer(v,(),0)[0] if left>0 else p.roller.values(v)
                i=q.index(max(q))
            left=max(0,left-1)
        need(type(i)==int and 0<=i<len(v.actions),"referee index")
        s=s.play(v.actions[i])
        steps.append(i)
    return [s.scores[start],int(s.winner==start)],steps


def scores(v,ids,n,p,end,audit=False):
    validate(v)
    need(len(ids)==2 and len(set(ids))==2 and all(type(i)==int and 0<=i<len(v.actions) for i in ids),"candidates")
    init(p)
    sims=list(worlds(v,n))
    start=monotonic()
    control=p.roller.evaluate(v,ids,[s.hands[1-v.seat] for s in sims])
    base_sec=monotonic()-start
    start=monotonic()
    new=[[fast(s,i,p,end) for i in ids] for s in sims]
    new_sec=monotonic()-start
    trace=[]
    for j,s in enumerate(sims):
        arms=[]
        for k,i in enumerate(ids):
            points,signs=control[k]
            need(signs[j] in (-1,1),"baseline outcome")
            base=[points[j],int(signs[j]>0)]
            mix=new[j][k]
            if audit:
                need(slow(s,i,p,end,0)[0]==base,"e11")
                truth,path=slow(s,i,p,end,3)
                need(truth==mix[:2] and path[1:1+len(mix[2])]==mix[2],("handoff",j,i,truth,mix))
            arms.append([base,mix])
        trace.append(arms)
    return trace,[base_sec,new_sec]


def pilot():
    start=monotonic()
    end=end_at(70)
    source=HERE.parent/"round6/pilot/selection.json"
    need(digest(source)=="92b8efa51d02fc3012d9162b6332d3ec3501cefaa36a780c8a507b9e05a22185","pilot")
    p=Paired()
    full=[]
    sec=[0.,0.]
    for q in read(source):
        s=deal(q["seed"])
        v=View.from_state(s)
        rows,cost=scores(v,q["ids"],8,p,end)
        alt=next(w for w in worlds(v,8) if w.hands[1-v.seat]!=s.hands[1-v.seat])
        need(scores(View.from_state(alt),q["ids"],8,p,end,True)[0]==rows,"hidden hand")
        full.append(q|dict(trace=rows))
        sec=[x+y for x,y in zip(sec,cost)]
    try:
        decision(s,p,True)
    except ValueError:
        pass
    else:
        raise ValueError("State admitted")
    save(HERE/"pilot-traces.json",full)
    # Short cost-only deep check on already frozen pilot worlds.
    t=monotonic()
    timed=0
    for q in full[:2]:
        v=View.from_state(deal(q["seed"]))
        for state in worlds(v,2):
            for i in q["ids"]:
                continuation(state,i,end)
                timed+=1
    cost=monotonic()-t
    result=dict(deals=len(full),hidden_replacements=len(full),continuations_checked=512,
                handoffs=sum(x[1][3]==3 for q in full for pair in q["trace"] for x in pair),
                feature_seconds=sec,deep_games=timed,deep_s=cost,seconds=monotonic()-start,
                sha=digest(HERE/"pilot-traces.json"),code=digest(Path(__file__)),
                root=CFG["sha256"],roller=CFG["roller_sha"])
    save(HERE/"pilot.json",result)
    print(result)


if __name__=="__main__":
    pilot()
