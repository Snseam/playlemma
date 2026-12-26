"""Self-trained model inference. No teacher model or weights are imported."""
from pathlib import Path
import ctypes as C
from functools import lru_cache
import struct
from statistics import fmean
from pp45.engine import DECK, PASS, RANKS
from pp45.belief import sample_hands
from pp45.oracle import one_card_values

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/"challenge_data"
H=C.c_uint64
I=C.c_int
F=C.c_double
TYPES=('single','pair','bomb','straight','pairs','triple','plane','four','pass')
class M(C.Structure):
    _fields_=[('cards',H),('kind',I),('rank',I),('n',I),('k',I)]


unit={r:1<<(3*i) for i,r in enumerate(RANKS)}
def pack(h):
    return sum(unit[r] for r in h)


@lru_cache(maxsize=30000)
def convert(m):
    if not m or m==PASS:
        return M(0,8,0,0,0)
    n=len(m.cards)
    k=n if m.kind=='straight' else n//2 if m.kind=='pairs' else max(2,n//5) if m.kind=='plane' else 1
    return M(pack(m.cards),TYPES.index(m.kind),RANKS.index(m.rank),n,k)


def information(view):
    p=[13]*16
    for i,(a,m) in enumerate(view.history):
        if m==PASS:
            t=convert(view.history[i-1][1])
            ix=8*(a!=view.seat)+t.kind
            p[ix]=min(p[ix],t.rank)
    return p


class Student:
    def __init__(self, file):
        self.lib=C.CDLL(str(ROOT/"cache"/"student.so"))
        self.lib.set_student.argtypes=[C.POINTER(C.c_float),I]
        self.lib.set_student.restype=I
        self.lib.score_samples.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,
            C.POINTER(H),I,I,C.POINTER(F),C.POINTER(I),C.POINTER(I),C.POINTER(C.c_float)]
        self.lib.score_samples.restype=None
        raw=Path(file).read_bytes()
        self.params=(C.c_float*(len(raw)//4)).from_buffer_copy(raw)
        if len(raw)%4 or not self.lib.set_student(self.params,len(self.params)):
            raise ValueError("Wrong student dimensions")
        Student.current=self

    def infer(self,v,hands=(),top=7,features=False):
        if Student.current is not self:
            self.lib.set_student(self.params,len(self.params))
            Student.current=self
        n=len(v.actions)
        moves=(M*n)(*map(convert,v.actions))
        worlds=(H*len(hands))(*map(pack,hands))
        nw=len(hands)
        preds=(F*n)()
        scores=(I*(n*nw))()
        wins=(I*(n*nw))()
        x=(C.c_float*(n*384))() if features else None
        h=pack(v.hand)
        pool=pack(DECK)-h-sum(pack(m.cards) for _,m in v.history)
        self.lib.score_samples(h,pool,v.opp_n,convert(v.target),(I*16)(*information(v)),
                             moves,n,worlds,nw,top,preds,scores,wins,x)
        order=sorted(range(n),key=lambda i:-preds[i])[:top]
        if any(abs(i)>100 for i in scores) or any(not all(wins[i*nw:(i+1)*nw]) for i in order):
            raise ArithmeticError("Invalid continuation")
        return list(preds),{i:(scores[i*nw:(i+1)*nw],wins[i*nw:(i+1)*nw]) for i in order},x

    def choose(self,v,worlds=64,top=7,bonus=5.,prior=6.):
        if len(v.actions)==1:
            return 0
        if v.opp_n==1 and len(v.hand)<=8:
            hands=sample_hands(v.hand,1,v.history,v.seat,48)
            if hands:
                values=one_card_values(v.hand,hands,v.target)
                return max(range(len(v.actions)),key=lambda i:values[v.actions[i]])
        for i,a in enumerate(v.actions):
            if v.hand==a.cards:
                return i
        hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds) if worlds else ()
        q,rows,_=self.infer(v,hands,top)
        if not hands:
            return max(range(len(q)),key=q.__getitem__)
        return max(rows,key=lambda i:(fmean(rows[i][0])+bonus*fmean(rows[i][1])+prior*q[i],q[i]))
