"""Two frozen, local networks. No access to any opponent model or private state."""
from dataclasses import replace
from functools import lru_cache
from statistics import fmean
from .policy import network
from .generate import OUT,CACHE
from challenge.student import Student,H,I,M,F
from pp45.belief import sample_hands
from pp45.engine import DECK,remove,legal
import ctypes as C


class Continuation(Student):
    def __init__(self, name, binary="light.so"):
        self.lib=C.CDLL(str(CACHE/binary))
        self.lib.set_student.argtypes=[C.POINTER(C.c_float),I]
        self.lib.set_student.restype=I
        self.lib.score_samples.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,
            C.POINTER(H),I,I,C.POINTER(F),C.POINTER(I),C.POINTER(I),C.POINTER(C.c_float)]
        self.lib.score_samples.restype=None
        buf=(OUT/name).read_bytes()
        self.params=(C.c_float*(len(buf)//4)).from_buffer_copy(buf)
        if len(buf)%4 or not self.lib.set_student(self.params,len(self.params)):
            raise ValueError("model size")

    def infer(self,*a,**kw):
        # Each shared library has its own constant weights and cache.
        old=getattr(Student,"current",None)
        Student.current=self
        try:return super().infer(*a,**kw)
        finally:Student.current=old


@lru_cache(maxsize=1)
def fast():
    return Continuation("small-5.bin")


def finish(v,extra):
    direct=next((i for i,a in enumerate(v.actions) if a.cards==v.hand),None)
    if direct is not None and extra and len(v.hand)>=6:
        for i,m in reversed(list(enumerate(v.actions))):
            if m.kind!="bomb":continue
            r=remove(v.hand,m.cards)
            if not any(a.cards==r for a in legal(r,v.opp_n)):continue
            unseen=remove(DECK,v.hand+tuple(c for _,a in v.history for c in a.cards))
            if v.opp_n<4 or not any(x>m.rank and unseen.count(x)==4 for x in set(unseen)):
                return i
    return direct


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
