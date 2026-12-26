"""Exact unilateral continuation vs frozen deep given an explicit root range.
The maximizing player never gets to branch on the other player's private hand.
"""
from collections import Counter,defaultdict
from itertools import combinations
from pp45.engine import State,DECK,remove,legal
from pp45.player import View
import numpy as np

def worlds(v):
    pool=remove(DECK,v.hand+tuple(r for _,m in v.history for r in m.cards))
    if len(pool)!=15+v.opp_n:raise ValueError('incomplete history')
    for hand,w in Counter(combinations(pool,v.opp_n)).items():
        before=hand;ours=len(v.hand)
        for i in range(len(v.history)-1,-1,-1):
            p,a=v.history[i]
            if p==v.seat:ours+=len(a.cards);continue
            before=tuple(sorted(before+a.cards))
            last=v.history[i-1][1] if i and v.history[i-1][1].cards else None
            if a not in legal(before,ours,last):break
        else:yield hand,w

def solve(v,opponent,posterior,rounds=32):
    hh,mass=zip(*worlds(v))
    weights=np.asarray(mass)*posterior(v,hh)
    weights/=weights.sum()
    roots=[]
    for h,w in zip(hh,weights):
        hands=(v.hand,h) if v.seat==0 else (h,v.hand)
        s=State(hands,v.seat,v.target,v.bombs if v.seat==0 else v.bombs[::-1],v.history)
        roots.append((s,w))
    # Sequence tree. Common action paths share an information set, even after a pass.
    rows=[];visits=0
    def build(group):
        nonlocal visits
        visits+=1;s=group[0][0]
        if s.winner is not None:
            return float(sum(w*t.scores[v.seat] for t,w in group)),[]
        if s.turn!=v.seat:
            parts=defaultdict(list)
            for t,w in group:
                view=View.from_state(t)
                m=view.actions[0 if len(view.actions)==1 else opponent(view)]
                parts[m].append((t.play(m),w))
            total=0.;nodes=[]
            for a in parts.values():
                val,ids=build(a);total+=val;nodes+=ids
            return total,nodes
        moves=s.actions()
        if len(moves)==1:return build([(t.play(moves[0]),w) for t,w in group])
        branches=[build([(t.play(m),w) for t,w in group]) for m in moves]
        idx=len(rows);rows.append(branches)
        return 0.,[idx]
    build(roots)
    exact=[];regrets=[];avg=np.zeros(len(v.actions))
    for branches in rows:
        values=np.array([b+sum(exact[j] for j in children) for b,children in branches])
        exact.append(values.max());regrets.append(np.zeros_like(values))
    for i in range(1,rounds+1):
        util=[]
        for r,branches in zip(regrets,rows):
            q=np.array([b+sum(util[j] for j in children) for b,children in branches])
            p=r/r.sum() if r.any() else np.full(len(q),1/len(q))
            value=p@q;util.append(value)
            r[:]=np.maximum(0.,r+q-value)
        avg+=i*p
    # Exact root backup breaks ties using the learned CFR+ policy.
    return dict(choice=max(range(len(values)),key=lambda j:(values[j],avg[j])),net=values.tolist(),
                cfr=(avg/avg.sum()).tolist(),worlds=len(hh),mass=sum(mass),nodes=visits)
