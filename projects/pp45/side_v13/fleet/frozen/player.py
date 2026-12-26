"""A net-score response to the published V12 deep policy. No seat or seed lookup."""
from .evidence import *
from .ending import solve
from pp45.player import View
from compact.policy import Player
from compact.nine import finish
from v11.policy import shortlist
from gpu.sample_fast import sample_hands
from v11 import ending
from v12 import accelerator,deep
from collections import Counter
from threading import RLock
LOCK=RLock()
class Response:
    def __init__(self,temp=.88,mix=.04,bonus=1.35,exact=True,limit=14):
        self.limit=limit;self.temp=temp;self.mix=mix;self.bonus=bonus;self.exact=exact
        self.beta={k:np.asarray(z['parameters']) for k,z in read(D/'weights.json').items()}
        cfg=spec()['matches'][0]['first']
        self.phase=cfg['alt'];self.root=Player(ROOT/cfg['root']);self.roller=accelerator.Fast()
        self.light=model()[2];self.counts=Counter()
        self.enemy=lru_cache(4096)(deep.choose)
    def weights(self,v,hands):
        if v.opp_n==15:return np.ones(len(hands))
        x=evidence(v,hands)
        t=x@self.beta['late' if v.opp_n<=6 else 'early']*self.temp
        z=np.exp(t-t.max())
        return (1-self.mix)*z/z.mean()+self.mix
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('public View required')
        with LOCK:
            if len(v.actions)==1:return 0
            if v.opp_n>self.limit:return deep.choose(v)
            i=finish(v,True)
            if i is not None:return i
            if v.opp_n==1:
                i=ending.choose(v,0.)
                if i is not None:self.counts['one']+=1;return i
            if self.exact and v.opp_n==2 and len(v.hand)<=3:
                result=solve(v,self.enemy,self.weights)
                self.counts['exact']+=1;self.counts['support']+=result['worlds']
                self.counts['cfr_same']+=int(np.argmax(result['cfr'])==result['choice'])
                return result['choice']
            stage='open' if not v.history else 'late' if v.opp_n<=6 else 'follow' if v.target else 'renew'
            z=self.phase[stage];q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,z['top'],z['cut'],0)
            if len(ids)==1:return ids[0]
            hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,z['n'])
            if not hands:return ids[0]
            if not self.roller.lib.fast11_init(self.light.ctypes.data_as(C.POINTER(C.c_float)),len(self.light)):raise ValueError('rollout')
            self.counts['rollouts']+=len(hands)*len(ids)
            weights=np.ones(len(hands))
            if 1<v.opp_n<15:
                unique,inv=np.unique(np.asarray(hands),axis=0,return_inverse=True)
                # Normalize with physical sample multiplicity, including identical rank hypotheses.
                x=evidence(v,[tuple(a) for a in unique.tolist()])
                t=(x@self.beta['late' if v.opp_n<=6 else 'early'])[inv.ravel()]*self.temp
                w=np.exp(t-t.max());weights=(1-self.mix)*w/w.mean()+self.mix
            rows=self.roller.evaluate(v,ids,hands)
            vals=[weights@(np.array(a)+self.bonus*np.array(b))/len(hands)+z['prior']*q[i] for i,(a,b) in zip(ids,rows)]
            return ids[max(range(len(ids)),key=lambda j:(vals[j],q[ids[j]]))]
