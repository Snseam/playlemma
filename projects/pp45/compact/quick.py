"""Two frozen, local networks. No access to any opponent model or private state."""
from dataclasses import replace
from functools import lru_cache
from statistics import fmean
from .policy import network
from .generate import OUT,CACHE
from challenge.student import Student,H,I,M,F
from pp45.belief import sample_hands
from pp45.engine import DECK,remove,legal
from .nine import Continuation,finish


@lru_cache(maxsize=1)
def fast():
    return Continuation("small-5.bin","quick.so")


def decide(v,file="v8-6.bin",worlds=36,top=3,prior=6.,bonus=1.,early=0,
           stage=0,cut=0.,light=True,extra=True):
    if len(v.actions)==1:return 0
    if worlds:
        terminal=finish(v,extra)
        if terminal is not None:return terminal
    model=network(file)
    q=model.infer(v)[0]
    ids=sorted(range(len(q)),key=lambda i:-q[i])[:top]
    if not worlds:return ids[0]
    if cut:
        ids=[i for i in ids if q[i]>=q[ids[0]]-cut]
        if len(ids)==1:return ids[0]
    budget=early if early and len(v.hand)>=9 and v.target is None else worlds
    hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,budget)
    if not hh:return ids[0]
    roller=fast() if light else model
    sums={i:0. for i in ids}
    def score(keep,chunk):
        sub=replace(v,actions=tuple(v.actions[i] for i in keep))
        rows=roller.infer(sub,chunk,len(keep))[1]
        for j,i in enumerate(keep):
            pts,sign=rows[j]
            sums[i]+=sum(pts)+bonus*sum(sign)
    def key(i,n):
        return sums[i]/n+prior*q[i],q[i]
    if stage and len(ids)>2 and len(hh)>stage and v.opp_n!=1:
        score(ids,hh[:stage])
        ids=sorted(ids,key=lambda i:key(i,stage),reverse=True)[:2]
        score(ids,hh[stage:])
    else:score(ids,hh)
    return max(ids,key=lambda i:key(i,len(hh)))


def base(v):return decide(v)
def variable(v):return decide(v,worlds=34,top=5,early=52,stage=12,cut=.15)
def fuller(v):return decide(v,worlds=24,top=5,early=34,stage=10,cut=.15,light=False)

def p32(v):return decide(v,worlds=32,top=3,prior=7,bonus=1,cut=.15)
def p28(v):return decide(v,worlds=28,top=3,prior=7,bonus=1,cut=.15)
