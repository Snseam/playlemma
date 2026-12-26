"""Frozen student search using only visible cards. No opponent checkpoint imports."""
from functools import lru_cache
import ctypes as C
from statistics import fmean
from challenge.student import Student,H,I,M,F
from pp45.belief import sample_hands
from pp45.engine import DECK,PASS,remove
from .generate import OUT,CACHE,PREVIOUS

class Player(Student):
    def __init__(self,file):
        self.lib=C.CDLL(str(CACHE/"player.so"))
        self.lib.set_student.argtypes=[C.POINTER(C.c_float),I]
        self.lib.set_student.restype=I
        self.lib.score_samples.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,
            C.POINTER(H),I,I,C.POINTER(F),C.POINTER(I),C.POINTER(I),C.POINTER(C.c_float)]
        self.lib.score_samples.restype=None
        buf=file.read_bytes()
        self.params=(C.c_float*(len(buf)//4)).from_buffer_copy(buf)
        if not self.lib.set_student(self.params,len(self.params)):raise ValueError("model")
        Student.current=self


@lru_cache(maxsize=4)
def network(name):
    path=(PREVIOUS if name.startswith(("v6","student")) else OUT)/name
    return Player(path)


def balanced(v,n):
    # A complement is a legal marginal sample if there were no prior forced
    # constraints on the opponent. Drop extra random cards when opp_n < 15.
    if any(p!=v.seat and a==PASS for p,a in v.history) or v.opp_n==1 or len(v.hand)==1:
        return sample_hands(v.hand,v.opp_n,v.history,v.seat,n)
    from random import Random
    rng=Random(repr((v.hand,v.opp_n,v.history,v.seat)))
    pool=list(remove(DECK,v.hand+tuple(c for _,m in v.history for c in m.cards)))
    out=[]
    if len(pool)!=v.opp_n+15:raise ValueError("incomplete history")
    for i in range((n+1)//2):
        rng.shuffle(pool)
        out.append(tuple(sorted(pool[:v.opp_n])))
        out.append(tuple(sorted(pool[-v.opp_n:])))
    return tuple(out[:n])


def decide(v,file="v8-6.bin",worlds=16,top=5,prior=8.,bonus=2.,paired=True):
    if len(v.actions)==1:return 0
    model=network(file)
    if worlds:
        for i,a in enumerate(v.actions):
            if a.cards==v.hand:return i
        hh=balanced(v,worlds) if paired else sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
    else:hh=()
    q,rows,_=model.infer(v,hh,top)
    if not hh:return max(range(len(q)),key=q.__getitem__)
    def key(i):
        points,signs=rows[i]
        return fmean(points)+bonus*fmean(signs)+prior*q[i],q[i]
    return max(rows,key=key)


def sixteen(v):return decide(v)
def twenty(v):return decide(v,worlds=20)
def eight(v):return decide(v,worlds=8)
