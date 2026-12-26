"""PP45 arena. Each policy is passed only a public View. No live model calls."""
import ctypes as C
import os, json, time, hashlib
from pathlib import Path
from functools import lru_cache
from statistics import fmean
from pp45.engine import DECK, PASS, RANKS, deal, show, remove
from pp45.player import View, label
from pp45.belief import sample_hands
from pp45.oracle import one_card_values
from pp45.forecast import _continue
from .model import weights

H = C.c_uint64
I = C.c_int
F = C.c_double
TYPES = ('single','pair','bomb','straight','pairs','triple','plane','four','pass')
NAMES = ('单张','对子','炸弹','顺子','连对','三带','飞机','四带三')
class M(C.Structure):
    _fields_=[('cards',H),('kind',I),('rank',I),('n',I),('k',I)]
    def key(self):
        return (self.cards,self.kind,self.rank,self.n,self.k)

lib=C.CDLL(str(Path(__file__).parent/'cache'/'sim.so'))
lib.init.argtypes=[C.POINTER(C.c_float)]
lib.init.restype=None
lib.legalset.argtypes=[H,I,C.POINTER(M),C.POINTER(M),I]
lib.legalset.restype=I
lib.evaluate.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,C.POINTER(H),I,I,C.POINTER(F),C.POINTER(I)]
lib.evaluate.restype=None
params=(C.c_float*140417)(*weights())
lib.init(params)
unit={r:1<<(3*i) for i,r in enumerate(RANKS)}
def pack(h):return sum(unit[r] for r in h)
@lru_cache(maxsize=50000)
def convert(m):
    if not m or m==PASS:return M(0,8,0,0,0)
    n=len(m.cards)
    rank=RANKS.index(m.rank)
    k=n if m.kind=='straight' else n//2 if m.kind=='pairs' else n//5 if m.kind=='plane' else 1
    if m.kind=='plane' and k<2:k=2
    return M(pack(m.cards),TYPES.index(m.kind),rank,n,k)
def information(view):
    p=[13]*16
    for i,(a,m) in enumerate(view.history):
        if m==PASS:
            t=convert(view.history[i-1][1])
            ix=8*(a!=view.seat)+t.kind
            p[ix]=min(p[ix],t.rank)
    return p

def native(view, samples, kuapao):
    n=len(view.actions)
    actions=(M*n)(*map(convert,view.actions))
    nw=len(samples)
    worlds=(H*nw)(*map(pack,samples))
    priors=(F*n)()
    scores=(I*(nw*n))(*([-999]*(nw*n)))
    us=pack(view.hand)
    pool=pack(DECK)-us-sum(pack(m.cards) for _,m in view.history)
    lib.evaluate(us,pool,view.opp_n,convert(view.target),(I*16)(*information(view)),
                 actions,n,worlds,nw,2 if kuapao else 0,priors,scores)
    data={i:scores[i*nw:(i+1)*nw] for i in range(n) if nw and scores[i*nw]!=-999}
    if any(abs(x)>100 for row in data.values() for x in row):raise ValueError('out of range')
    return list(priors),data

def pick(view, policy):
    acts=view.actions
    if len(acts)==1:return 0,{'mode':'forced'}
    kp=policy.startswith('K')
    if kp:
        for i,m in enumerate(acts):
            if m.cards==view.hand:return i,{'mode':'finish'}
    n=int(policy[1:]) if kp else 48
    sample=sample_hands(view.hand,view.opp_n,view.history,view.seat,limit=n)
    if not sample:
        if kp:
            prior,_=native(view,(),True)
            return max(range(len(acts)),key=prior.__getitem__),{'mode':'empty-net'}
        return acts.index(_continue(view.hand,view.opp_n,view.target,0)),{'mode':'empty-rule'}
    if not kp and view.opp_n==1 and len(view.hand)<=8:
        values=one_card_values(view.hand,sample,view.target)
        scores={i:values[m] for i,m in enumerate(acts)}
        mode='exact'
    else:
        priors,rows=native(view,sample,kp)
        scores={i:fmean(row)+10*priors[i] for i,row in rows.items()}
        mode='kuapao' if kp else 'v2'
    order=sorted(scores,key=lambda i:(-scores[i],-priors[i] if mode=='kuapao' else 0))
    return order[0],{'mode':mode,'n':len(sample),'top':[[i,round(scores[i],6)] for i in order[:2]]}

def game(seed,seat,k):
    s=deal(seed)
    start=s
    steps=[]
    while s.winner is None:
        v=View.from_state(s)
        choice,details=pick(v,'V2' if s.turn==seat else k)
        move=v.actions[choice]
        steps.append([s.turn,choice,label(move),len(v.actions),details])
        s=s.play(move)
    return dict(seed=seed,seat=seat,kuapao=k,first=start.turn,hands=list(map(show,start.hands)),
                winner=s.winner,score=s.scores[seat],bombs=list(s.bombs),left=list(map(show,s.hands)),steps=steps)

def pair(arg):
    seed,k=arg
    return [game(seed,s,k) for s in (0,1)]

if __name__=='__main__':
    for k in ['K8','K48']:
        t=time.monotonic()
        for seed in range(190451,190456):
            pair((seed,k))
            print(k,seed,round(time.monotonic()-t,3),flush=True)
