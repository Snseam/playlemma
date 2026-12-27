"""Paired public simulations; no seed, real opposing hand or outcome argument."""
from pathlib import Path
from time import monotonic, process_time
from random import Random
from itertools import combinations
import json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round2"))
from preflight import end_at, read
from run import digest, check, deep, deal, View
from research.pp45_league.paired import Paired, validate
from pp45.engine import State, DECK, remove, show
from audit import continuation

PLAN=read(HERE/"plan.json")
def need(x, why):
    if not x:
        raise ValueError(why)

need(digest(HERE/"plan.json")=="90960185af7a56c63950bef84b72a776d546084a167d144bcc422b917e422367","protocol")

def save(path,obj):
    with path.open("x") as f:
        print(json.dumps(obj,separators=(",",":")),file=f,flush=True)

def init(p):
    need(p.roller.lib.fast11_init(p.params,len(p.params)),"e11")

def games(v,n):
    validate(v)
    rng=Random("pp45-flip7/v1/"+show(v.hand))
    stock=remove(DECK,v.hand)
    for _ in range(n):
        h=tuple(sorted(rng.sample(stock,15)))
        yield State((v.hand,h) if not v.seat else (h,v.hand),v.seat)

def select(rv,p):
    finish=next((i for i,a in enumerate(rv.actions) if rv.hand==a.cards),None)
    if finish is not None:
        return [finish,finish],0
    q=p.roller.values(rv)
    order=sorted(range(len(q)),key=lambda i:-q[i])[:PLAN["top"]]
    good=[i for i in order if q[order[0]]-q[i]<=PLAN["cut"]]
    if len(good)==1:
        return good*2,0
    a,b=min(combinations(good,2),key=lambda z:(q[z[0]]-q[z[1]],-q[z[0]],*z))
    return [a,b],q[a]-q[b]

def referee_e11(s,i,p,end):
    seat=s.turn
    steps=[]
    while s.winner is None:
        check(end)
        v=View.from_state(s)
        if steps:
            i=next((j for j,m in enumerate(v.actions) if m.cards==v.hand),None)
            if i is None:
                q=p.roller.values(v)
                i=max(range(len(q)),key=q.__getitem__) if len(q)>1 else 0
        need(type(i)==int and 0<=i<len(v.actions),"illegal")
        steps.append(i)
        s=s.play(v.actions[i])
    return [s.scores[seat],1 if s.winner==seat else -1],steps

def feature(v,ids,n,p,end,audit=False):
    validate(v)
    need(len(ids)==2 and len(set(ids))==2 and all(type(i)==int and 0<=i<len(v.actions) for i in ids),"leads")
    init(p)
    trace=[]
    for s in games(v,n):
        check(end)
        need(View.from_state(s)==v,"world")
        group=[]
        for lead in ids:
            after=s.play(v.actions[lead])
            rv=View.from_state(after)
            pair,gap=select(rv,p)
            # Opponent's public view selects replies. Only after selection does
            # the simulator supply the opener's remaining cards to the referee.
            outcomes=[[a[0],b[0]] for a,b in p.roller.evaluate(rv,pair,[after.hands[v.seat]])]
            if audit:
                q=p.roller.values(rv)
                legal=after.actions()
                finish=[i for i,a in enumerate(legal) if a.cards==rv.hand]
                eligible=sorted((i for i,x in enumerate(q) if x>=max(q)-.205),key=lambda i:(-q[i],i))[:3]
                if finish or len(eligible)==1:
                    chosen=[(finish or eligible)[0]]*2
                else:
                    chosen=list(min(zip(eligible,eligible[1:]),key=lambda z:(abs(q[z[1]]-q[z[0]]),-q[z[0]],*z)))
                need(chosen==pair,"closest pair")
                for j,a in enumerate(pair):
                    expected,_=referee_e11(after,a,p,end)
                    need(expected==outcomes[j],("native mismatch",lead,a,expected,outcomes[j]))
            need(all(x[1] in (-1,1) for x in outcomes),"incomplete")
            need(pair[0]!=pair[1] or outcomes[0]==outcomes[1],"forced flip")
            group.append([pair,gap,outcomes])
        trace.append(group)
    return summarize(trace)|dict(trace=trace)

def summarize(trace):
    flips=[sum(g[j][2][0][1]!=g[j][2][1][1] for g in trace) for j in (0,1)]
    eligible=[sum(g[j][0][0]!=g[j][0][1] for g in trace) for j in (0,1)]
    return dict(flips=flips,eligible=eligible,score=max(flips),worlds=len(trace))

def pilot():
    end=end_at(60)
    t=monotonic()
    path=HERE.parent/"round6/pilot/selection.json"
    need(digest(path)=="92b8efa51d02fc3012d9162b6332d3ec3501cefaa36a780c8a507b9e05a22185","selection")
    p=Paired()
    rows=[]
    duration=0
    for q in read(path):
        v=View.from_state(deal(q["seed"]))
        start=monotonic()
        r=feature(v,q["ids"],8,p,end)
        duration+=monotonic()-start
        other=next(g for g in games(v,8) if g.hands[1-v.seat]!=deal(q["seed"]).hands[1-v.seat])
        need(feature(View.from_state(other),q["ids"],8,p,end,True)==r,"hidden hand")
        rows.append(q|r)
    try:
        feature(other,[0,1],8,p,end)
    except ValueError:
        pass
    else:
        raise ValueError("full state allowed")
    save(HERE/"pilot-traces.json",rows)
    report=dict(deals=len(rows),worlds=128,reply_sets=256,continuations_checked=512,
                eligible=sum(sum(r["eligible"]) for r in rows),flips=sum(sum(r["flips"]) for r in rows),
                hidden_replacements=len(rows),feature_seconds=duration,total_seconds=monotonic()-t,
                sha=digest(HERE/"pilot-traces.json"),code=digest(Path(__file__)))
    save(HERE/"pilot.json",report)
    print(report)

if __name__=="__main__":
    pilot()
