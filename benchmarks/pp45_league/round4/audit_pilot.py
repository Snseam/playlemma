"""Cross-check public routes via referee and all matched terminal outcomes per action."""
from collections import Counter
from math import comb
from random import Random
from time import monotonic
from prepare import HERE, digest, read, deal, View, case, check, end_at, json, RANKS, DECK, remove
from decompose import parts, Paired
from pp45.engine import State, PASS, legal
from verify_risk import exact


def require(ok, why):
    if not ok:
        raise ValueError(why)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replay(s, g, lead):
    seat=s.turn
    require(g["steps"][0]==lead and g["seat"]==seat, "opening")
    for i in g["steps"]:
        require(type(i)==int and 0<=i<len(s.actions()), "illegal step")
        s=s.play(s.actions()[i])
    require((g["score"],g["winner"],g["left"],g["bombs"])==
            (s.scores[seat],s.winner,list(map(len,s.hands)),list(s.bombs)), "terminal")
    return len(g["steps"])


def native_check(end):
    p=Paired()
    require(p.roller.lib.fast11_init(p.params,len(p.params)), "weights")
    src=HERE/"components.jsonl"
    require(digest(src)==read(HERE/"components.json")["sha"], "changed components")
    rows=records(src)
    labels=records(HERE.parent/"round3/bias.jsonl")
    games={}
    for b in ("a","b"):
        f=HERE.parent/"round2"/b
        require(digest(f/"games.jsonl")==read(f/"summary.json")["report"]["sha256"],"changed labels")
        for x in records(f/"games.jsonl"):
            if x["base"]!=x["opening"]["action"]:
                games[x["seed"]]=x
    require(len(rows)==len(games)==212 and len({r["seed"] for r in rows})==212,"deal count")
    total=Counter()
    groups={}
    for row,label in zip(rows,labels,strict=True):
        check(end)
        x=games[row["seed"]]
        ids=[x["base"],x["opening"]["action"]]
        require(row["seed"]==label["seed"] and ids==label["ids"],"labels")
        s=deal(row["seed"])
        v=View.from_state(s)
        original=[x["games"]["deep"][k][s.turn] for k in ("control","paired")]
        fast=row["fast_games"]
        native=p.roller.evaluate(v,ids,[s.hands[1-s.turn]])
        for i,a,b,(net,win) in zip(ids,original,fast,native,strict=True):
            total["steps"]+=replay(s,a,i)+replay(s,b,i)
            require((net[0],win[0])==(b["score"],1 if b["winner"]==s.turn else -1),"native")
            total["actions_checked"]+=1
        for name,arms in (("deep",original),("matched",fast)):
            require((parts(arms[1])-parts(arms[0])).tolist()==row[name],"component delta")
        residual=[a-b for a,b in zip(row["matched"],row["deep"])]
        require(residual[1:]==[0,0],"nonzero special residual")
        category="winner_changed" if any(a["winner"]!=b["winner"] for a,b in zip(original,fast)) else "same_winners"
        batch="a" if row["seed"]<973000001 else "b"
        for key in (category,batch,"all"):
            g=groups.setdefault(key,Counter())
            g.update(deals=1,nonzero=int(residual[0]!=0),sum_error=residual[0],
                     absolute_error=abs(residual[0]),squared_error=residual[0]**2)
    return dict(totals=total,groups=groups)


def spec(m):
    copies={"single":1,"pair":2,"bomb":0,"four":4,"straight":1,"pairs":2,"triple":3,"plane":3}[m.kind]
    n=len(m.cards)
    length=(n if m.kind=="straight" else n//2 if m.kind=="pairs" else n//5 if m.kind=="plane" else 1)
    return (copies,length,RANKS.index(m.rank))


def ordinary(hand,rule):
    k,n,r=rule
    if not k:
        return False
    return any(all(hand.count(RANKS[j])>=k for j in range(high-n+1,high+1))
               for high in range(max(n-1,r+1),13 if n==1 else 12))


def audit_case(v,i,q,rng,counts,attempts):
    a=v.actions[i]
    own=remove(v.hand,a.cards)
    pool=remove(DECK,v.hand)
    require(q["lead"]==list(spec(a)) and q["stock"]==[pool.count(r) for r in RANKS],"public inputs")
    require(set(q)=={"stock","lead","own","routes"} and sum(q["stock"])==30,"redaction")
    require(q["own"]==max((RANKS.index(m.rank) for m in legal(own,15) if m.kind=="bomb"),default=-1),"own cap")
    routes={}
    for b in legal(own,15):
        last=remove(own,b.cards)
        if not last:
            routes={None:None}
            break
        if any(len(c.cards)==len(last) for c in legal(last,15)):
            routes[spec(b)]=b
    require(set(routes)=={tuple(z) if z else None for z in q["routes"]},"route coverage")
    exacts=exact(q)
    require(0<=exacts[2]<=exacts[0]<=comb(30,15)-exacts[1],"route upper bound")
    counts["routes"]+=len(routes)
    counts["kinds"][a.kind]+=1
    for _ in range(attempts):
        opp=tuple(sorted(rng.sample(pool,15)))
        bombs=[j for j,r in enumerate(RANKS) if opp.count(r)==4]
        avail=[j for j in bombs if a.kind!="bomb" or RANKS[j]>a.rank]
        no_regular=not ordinary(opp,q["lead"])
        expected=(no_regular and not avail, no_regular and bool(avail) and min(avail)>q["own"])
        moves=legal(opp,len(own),a)
        forced=all(m.kind=="bomb" and legal(own,11,m)==(PASS,) for m in moves)
        require((moves==(PASS,),forced)==expected,"forced or overcall")
        counts["first_checks"]+=1
        counts["forced_bomb"]+=int(forced)
        if moves!=(PASS,):
            continue
        for shape,b in routes.items():
            if b is None:
                continue
            n=len(own)-len(b.cards)
            blocked=ordinary(opp,shape) or any(b.kind!="bomb" or RANKS[j]>b.rank for j in bombs)
            require(blocked==(legal(opp,n,b)!=(PASS,)),"route response")
            counts["second_checks"]+=1
            counts["report_single"]+=int(n==1)


def referee(end):
    rng=Random(270505)
    counts=Counter()
    counts["kinds"]=Counter()
    rows=read(HERE/"pilot/jobs.json")
    cases=records(HERE.parent/"round3/bias.jsonl")[:16]
    for j,label in enumerate(cases):
        check(end)
        v=View.from_state(deal(label["seed"]))
        for k,i in enumerate(label["ids"]):
            audit_case(v,i,rows[2*j+k],rng,counts,32)
    # Synthetic cases stress short finishes, ordinary four-with-three and pure bombs.
    from pp45.engine import parse
    for text in ("333344445566789","33344455667789T","334456789TJQKA2"):
        hand=parse(text)
        v=View.from_state(State((hand,remove(DECK,hand)[:15]),0))
        seen=set()
        for i,a in enumerate(v.actions):
            check(end)
            if a.kind in seen or len(a.cards)==15:
                continue
            seen.add(a.kind)
            audit_case(v,i,case(v,i),rng,counts,8)
    # With one card left, single replies must be the highest. Pass probability is unchanged.
    for r in RANKS:
        from pp45.engine import Move
        m=Move("single",(r,),r)
        opp=tuple(sorted(rng.sample(remove(DECK,(r,)),15)))
        require((legal(opp,1,m)==(PASS,))==(legal(opp,2,m)==(PASS,)),"report single pass")
        require(all(z.kind!="single" or z.rank==max(opp) for z in legal(opp,1,m)),"report single")
        counts["report_rules"]+=1
    require(len(counts["kinds"])==8 and counts["first_checks"]>=1024 and counts["second_checks"]>0,"coverage")
    return counts


if __name__=="__main__":
    start=monotonic()
    end=end_at(55)
    print(json.dumps(dict(referee=referee(end),matched=native_check(end),seconds=monotonic()-start),indent=2))
