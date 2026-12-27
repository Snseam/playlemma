"""Public observations only. No game seed, opponent ID or hidden state."""
from collections import Counter
from functools import lru_cache
import ctypes as C
import json
import numpy as np
from .inputs import BASE,D,sha,encode,View,sample_hands
from v11.policy import shortlist
from v11.filter import Posterior
from v11.posterior import features
from v11.ending import choose as single
from v12.deep import spec,choose as frozen
from v12.accelerator import Fast
from compact.policy import Player as Root
from compact.nine import finish
from v13.player import LOCK
from pp45.engine import DECK,remove,RANKS
from itertools import combinations
from math import comb
from pp45.engine import legal

@lru_cache(1024)
def exact(v):
    """Aggregate physical multiplicities and check previous passes and report-single."""
    stock=remove(DECK,v.hand+tuple(c for _,a in v.history for c in a.cards))
    hands=Counter(combinations(stock,v.opp_n))
    ours=len(v.hand);later=()
    for t in reversed(range(len(v.history))):
        seat,a=v.history[t]
        if seat==v.seat:ours+=len(a.cards)
        elif not a.cards:
            target=v.history[t-1][1]
            for h in list(hands):
                if legal(tuple(sorted(h+later)),ours,target)[0].cards:del hands[h]
        else:
            if ours==1 and a.kind=='single':
                for h in list(hands):
                    if max(h+later)>a.rank:del hands[h]
            later+=a.cards
    if not hands:raise ValueError('invalid observation')
    return tuple(hands),np.array(list(hands.values()),float)

class Agent:
    def __init__(self,net=0,limit=9,n=192,bonus=1.5,power=.9,mix=.06,prior=2.5,
                 stop=0,guard=0.,small=1.0,early=0,late=0,penalty=0.):
        self.opts=locals().copy();self.opts.pop('self')
        self.__dict__.update(self.opts);self.counts=Counter()
        cfg=spec()['matches'][0]['first']
        self.root=Root(BASE/cfg['root']);self.roller=Fast()
        self.buf=np.fromfile(BASE/cfg['roller'],'<f4')
        r=json.loads((D/'learn/report.json').read_text())['runs'][net]
        self.post=Posterior(D/'learn'/r['name'],r['sha'])
        self.old=Posterior(BASE/'v11_data/selected/filter.npz',json.loads((BASE/'v11_data/selected/player.json').read_text())['filter_sha'])
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('public View required')
        with LOCK:
            if len(v.actions)==1:return 0
            if v.opp_n>self.limit and not self.stop and not self.early:return frozen(v)
            k=finish(v,True)
            if k is not None:return k
            if v.opp_n==1:
                k=single(v,2.)
                if k is not None:return k
            if not self.roller.lib.fast11_init(self.buf.ctypes.data_as(C.POINTER(C.c_float)),len(self.buf)):raise ValueError('roller')
            q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,6,.205,0)
            if len(ids)==1:return ids[0]
            old=v.opp_n>self.limit
            n=(576 if not v.history or v.opp_n<=6 else 544) if old else self.n
            if old and self.early:n=self.early
            if v.opp_n in (2,3):
                hh,counts=exact(v)
            else:
                hs=sample_hands(v.hand,v.opp_n,v.history,v.seat,n)
                if not hs:return ids[0]
                hh=hs;counts=np.ones(len(hh))
            if old:
                bonus=2. if v.history else 1.8
                prior=(2. if v.opp_n<=6 else 4.5) if v.history else 6.
                weights=np.asarray(self.old.weights(v,hh,.88 if v.opp_n<=6 else .8,.12)) if v.opp_n<15 else counts
            else:
                if v.opp_n>=4:
                    c=Counter(hh);hh=tuple(c);counts=np.asarray(list(c.values()),float)
                logits=self.post.logits(encode(v,hh)).astype(float)
                u=np.exp(self.power*(logits-logits.max()))
                weights=counts*(self.mix+(1-self.mix)*u*(counts.sum()/(counts@u)))
                bonus=self.small if v.opp_n<=3 else self.bonus
                prior=self.prior
            base=np.asarray([q[i] for i in ids])*prior
            def run(h):
                self.counts['rollouts']+=len(h)*len(ids)
                r=np.array(self.roller.evaluate(v,ids,h))
                z=r[:,0]+bonus*r[:,1]
                if self.penalty and not old:z=z+self.penalty*np.minimum(r[:,0]+5,0)
                return z
            if old and 0<self.stop<len(hh):
                a=run(hh[:self.stop]);w=weights[:self.stop]
                z=a@w/w.sum()+base;k=int(z.argmax());d=(a[k]-a)*w
                sd=d.std(1)*np.sqrt(len(w)*(1-len(w)/len(hh)))/w.sum()
                if all(i==k or z[k]-z[i]>self.guard*sd[i]+.04 for i in range(len(ids))):
                    self.counts['stop']+=1;return ids[k]
                a=np.column_stack([a,run(hh[self.stop:])])
            else:a=run(hh)
            y=a@weights/weights.sum()+base
            return ids[int(y.argmax())]
