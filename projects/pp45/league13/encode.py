from collections import Counter
from pp45.engine import DECK,PASS,RANKS,remove
import numpy as np
def features(v):
    unseen=Counter(DECK);unseen.subtract(v.hand)
    caps=[17,17];last=None
    for p,m in v.history:
        unseen.subtract(m.cards)
        if p!=v.seat and m==PASS and last and last.kind in ('single','pair'):
            i=int(last.kind=='pair')
            caps[i]=min(caps[i],last.rank)
        last=m
    hs=Counter(v.hand)
    out=np.zeros((3,128),dtype=np.float32)
    for i,a in enumerate(v.actions):
        rem=remove(v.hand,a.cards);one=Counter(rem);r=a.rank
        x=[len(v.hand)/3,v.opp_n/3,int(v.target is None),int(v.opp_n==2),int(len(v.hand)==2),
           (v.target.rank if v.target else 0)/16,r/16,len(a.cards)/3, int(a.kind=='pair'),int(not rem),
           int(len(set(rem))==1),int(len(set(rem))<len(rem)),int(len(set(v.hand))<len(v.hand)),
           int(r==v.hand[-1]),int(r==v.hand[0]),int(hs[r]>len(a.cards)),int(a.kind=='single'),
           caps[0]/17,caps[1]/17,int(r>=caps[0]),int(r>=caps[1]),int(not v.target and len(a.cards)==2)]
        for k in [r,*list(rem),*([0]*(2-len(rem)))]:
            x.extend([k/16,unseen[k]/4,sum(unseen[t] for t in RANKS if k<t<=caps[0])/18,
                      sum(unseen[t]*(unseen[t]-1)/2 for t in RANKS if k<t<=min(caps))/24,
                      sum(unseen[t] for t in RANKS if t<=k)/18, int(k>=caps[0]), int(k>=caps[1])])
        for k in RANKS:
            x.extend([unseen[k]/4,hs[k]/3,one[k]/2,int(k==r),int(k>caps[0]),int(k>caps[1])])
        out[i,:len(x)]=x
    return out
