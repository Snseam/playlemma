"""Restrict late deviations to short and pair decisions. Weighted counts use exact support."""
from .player import Agent,View,finish,LOCK,np,shortlist,sample_hands,C,exact,encode
from v13.evidence import evidence
from .inputs import BASE
import json

class Focus(Agent):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.beta=np.array(json.loads((BASE/'v13_data/weights.json').read_text())['late']['parameters'])
    def __call__(self,v):
        if not isinstance(v,View):raise ValueError('public View')
        if v.opp_n>3 or v.opp_n==1:return super().__call__(v)
        if len(v.actions)==1:return 0
        k=finish(v,True)
        if k is not None:return k
        with LOCK:
            q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,6,.205,0)
            if len(ids)<2:return ids[0]
            hh,c=exact(v)
            assert self.roller.lib.fast11_init(self.buf.ctypes.data_as(C.POINTER(C.c_float)),len(self.buf))
            r=np.asarray(self.roller.evaluate(v,ids,hh),float)
            net=r[:,0];win=r[:,1]
            b=np.asarray(q)[ids]
            raw=net+2*b[:,None]
            j=int(np.argmax(raw[:,0]))
            if np.all(raw[j]>=raw):return ids[j]
            x=encode(v,hh);t=self.post.logits(x).astype(float)
            u=c*np.exp(self.power*(t-t.max()))
            p=(1-self.mix)*u/u.sum()+self.mix*c/c.sum()
            # Refine the top posterior ranks for score-critical decisions.
            score=net@p;sg=win@p
            j=int(np.argmax(score+2*b))
            if len(v.hand)>4 and v.actions[ids[j]].kind!='pair':
                order=np.argsort(-p)[:self.late]
                if len(order):
                    t2=evidence(v,[hh[k] for k in order])@self.beta
                    q2=c[order]*np.exp(.91*(t2-t2.max()))
                    p[order]=q2*p[order].sum()/q2.sum()
                return ids[int(np.argmax(net@p+2*b))]
            if len(v.hand)==3 and v.opp_n==2 and not v.target:
                # Prefer the singleton over exposing the pair when an immediate higher pair is likely.
                if len(set(v.hand))==2:
                    return ids[int(np.argmax(score+2*sg))]
            return ids[int(np.argmax(score+self.small*sg+self.prior*b))]
