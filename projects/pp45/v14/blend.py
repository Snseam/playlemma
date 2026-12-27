"""Public-history hand ranking with a first pass and a more costly shortlist audit."""
from .player import Agent,View,exact,LOCK,finish,np,C,shortlist
from v13.evidence import evidence
from .inputs import encode,D,BASE
import json

class Blend(Agent):
    def __init__(self,theta=.5,budget=40,style=0,**kw):
        super().__init__(**kw)
        self.beta=np.asarray(json.loads((BASE/'v13_data/weights.json').read_text())['late']['parameters'])
        self.theta=theta;self.budget=budget;self.style=style
    def __call__(self,v):
        if not isinstance(v,View):raise ValueError('public View')
        if not 2<=v.opp_n<=3:return super().__call__(v)
        if len(v.actions)==1:return 0
        direct=finish(v,True)
        if direct is not None:return direct
        with LOCK:
            q=self.root.infer(v,(),0)[0]
            ids=shortlist(v,q,6,.205,0)
            if len(ids)<2:return ids[0]
            hh,c=exact(v)
            logits=self.post.logits(encode(v,hh)).astype(float)
            assert self.roller.lib.fast11_init(self.buf.ctypes.data_as(C.POINTER(C.c_float)),len(self.buf))
            r=np.asarray(self.roller.evaluate(v,ids,hh),float)
            def weight(t):
                u=c*np.exp(self.power*(t-t.max()))
                return self.mix*c/c.sum()+(1-self.mix)*u/u.sum()
            w=weight(logits)
            sign=r[:,1];score=r[:,0]
            base=self.prior*np.asarray(q)[ids]
            # Avoid a second pass for high margin decisions, and when all worlds agree.
            raw=score+self.small*sign
            y=raw@w+base
            i=int(y.argmax())
            if len(hh)<2 or np.min(raw[i]-raw)>=0 or np.sort(y)[-2]<y[i]-1.25:return ids[i]
            order=np.argsort(-w)[:self.budget]
            audit=evidence(v,[hh[k] for k in order])@self.beta
            # Hold total mass of the subset constant. Compare hypotheses within it.
            correction=logits.copy()
            t=(1-self.theta)*logits[order]+self.theta*audit
            u=c[order]*np.exp(self.power*(t-t.max()))
            new=w.copy()
            new[order]=w[order].sum()*u/u.sum()
            net=score@new;win=sign@new
            if self.style==1:
                # Margin-dependent tradeoff. Keep most of the score while favoring wins near ties.
                z=net+base;allowed=z>=z.max()-.16
                return ids[int(np.argmax(np.where(allowed,z+2*win,-np.inf)))]
            return ids[int(np.argmax(net+self.small*win+base))]
