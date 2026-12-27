"""Public decisions. Seeds are only the outer referee's deal identifiers."""
import sys,json
from pathlib import Path
from random import Random
from statistics import mean,stdev
from math import sqrt
from time import monotonic,process_time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round11"))
from screen11 import (old_seeds,signature,WINDOWS,View,Paired,validate,need,save,read,digest,deep,deal,DECK,show,
                      remove,world,check,end_at,continuation)
PILOT=996130001
FIRST=996140001


def preflight(end):
    t=monotonic()
    test=set(range(PILOT,PILOT+128))|set(range(FIRST,FIRST+768))
    hands={signature(s) for s in test}
    public={deal(s).hands[deal(s).turn] for s in test}
    _,groups=old_seeds()
    prior=set.union(*groups.values())
    for s,n in [*WINDOWS.values(),(980000001,128),(981000001,2048),(982000001,2048),
        (975600000,7694),(991600001,640),(991700001,640),(992710001,1200),(992720001,1200),
        (992810001,1200),(992820001,1200),(993910001,800),(993920001,800),(994010001,800),
        (994020001,800),(995110001,800),(995120001,800)]:
        prior.update(range(s,s+n))
    need(len(hands)==len(test) and not prior&test,"deal overlap")
    for j,s in enumerate(prior):
        if not j%1024:
            check(end)
        need(signature(s) not in hands,"unordered hand overlap")
    save(HERE/"fresh.json",dict(prior=len(prior),reserved=len(test),distinct_views=len(public),overlap=0,seconds=monotonic()-t))


def leads(v,p):
    validate(v)
    before=deep.load().counts["rollouts"]
    base=deep.choose(v)
    n=deep.load().counts["rollouts"]-before
    alt=p.opening(v)
    need(n==alt["rollouts"] and base in alt["ids"] and alt["action"] in alt["ids"],"opening search")
    return [base,alt["action"]],n


def draws(v,domain,n):
    validate(v)
    pool=remove(DECK,v.hand)
    rng=Random("pp45-r13/"+domain+"/"+show(v.hand))
    return [tuple(sorted(rng.sample(pool,15))) for _ in range(n)]


def substitute(s):
    v=View.from_state(s)
    h=next(x for x in draws(v,"audit",4) if x!=s.hands[1-v.seat])
    alt=View.from_state(world(v,h))
    need(v==alt,"hidden hand replacement")
    return alt


def evaluate(v,ids,domain,n,end):
    validate(v)
    need(len(set(ids))==2 and all(0<=i<len(v.actions) for i in ids),"leads")
    labels=[]
    for h in draws(v,domain,n):
        s=world(v,h)
        pair=[]
        for i in ids:
            r=continuation(s,i,end)
            need(continuation(s,i,end,r["steps"])==r,"legal")
            pair.append(r)
        labels.append(pair)
    return labels


def pilot():
    t=monotonic()
    end=end_at(95)
    preflight(end)
    p=Paired()
    used=0
    clock=0
    rows=[]
    start=monotonic()
    for seed in range(PILOT,PILOT+128):
        check(end)
        used+=1
        s=deal(seed)
        v=View.from_state(s)
        ids,_=leads(v,p)
        if ids[0]==ids[1]:
            continue
        alt=substitute(s)
        need(leads(alt,p)[0]==ids and draws(alt,"pilot",8)==draws(v,"pilot",8),"swap")
        before=monotonic()
        path=evaluate(v,ids,"pilot",8,end)
        clock+=monotonic()-before
        rows.append(dict(seed=seed,ids=ids,labels=path))
        if len(rows)==4:
            break
    need(len(rows)==4,"insufficient pilot")
    save(HERE/"pilot-paths.json",rows)
    stats=dict(scanned=used,disagreements=4,trajectories=64,scan_s=monotonic()-start-clock,deep_s=clock,
               paths=digest(HERE/"pilot-paths.json"),fresh=digest(HERE/"fresh.json"),
               code=digest(Path(__file__)),seconds=monotonic()-t)
    save(HERE/"pilot.json",stats)
    print(stats)


if __name__=="__main__":
    pilot()
