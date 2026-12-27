"""Use the learned win signal only for short holdings or pair decisions."""
from .player import Agent,View,finish,LOCK,np,shortlist,sample_hands,C,exact,encode
from v13.compact import Specialist
from collections import Counter
class Select(Agent):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.ref=Specialist()

    def __call__(self,v):
        if not isinstance(v,View):raise ValueError('View only')
        if v.opp_n>3:return super().__call__(v)
        if len(v.actions)==1:return 0
        k=finish(v,True)
        if k is not None:return k
        if v.opp_n==1:return self.ref(v)
        with LOCK:
            if len(v.hand)==3 and v.opp_n==2:return self.ref(v)
            q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,6,.205,0)
            if len(ids)<2:return ids[0]
            # Preserve the ordered V13 range and its uniform floor. Only skip expensive
            # historical reweighting if the winner is independent of the range.
            h=sample_hands(v.hand,v.opp_n,v.history,v.seat,576)
            if not h:return ids[0]
            counter=Counter(h)
            hh=tuple(sorted(counter));mass=np.asarray([counter[x] for x in hh],float)
            assert self.roller.lib.fast11_init(self.buf.ctypes.data_as(C.POINTER(C.c_float)),len(self.buf))
            r=np.asarray(self.roller.evaluate(v,ids,hh),float)
            base=2*np.asarray(q)[ids]
            raw=r[:,0]+base[:,None]
            j=int(np.argmax(raw[:,0]))
            if np.all(raw[j]>=raw) and not(len(v.hand)==2 and v.opp_n==2):return ids[j]
            if len(v.hand)==2 and v.opp_n==2:return self.ref(v)
            w=self.ref.weights(v,hh)*mass
            net=r[:,0]@(w/w.sum())
            j=int(np.argmax(net+base))
            old=v.actions[ids[j]]
            if len(v.hand)>4 and old.kind!='pair':return ids[j]
            if len(v.hand)==3 and old.kind=='single':return ids[j]
            hs,c=exact(v)
            t=self.post.logits(encode(v,hs)).astype(float)
            u=c*np.exp(self.power*(t-t.max()))
            p=(1-self.mix)*u/u.sum()+self.mix*c/c.sum()
            r=np.array(self.roller.evaluate(v,ids,hs))
            score,sign=(r@p).T
            value=score+self.small*sign+self.prior*np.asarray(q)[ids]
            i=int(np.argmax(value))
            if i==j:return ids[j]
            if sign[i]-sign[j]<.08 or score[i]<score[j]-.4:return ids[j]
            if net[i]<net[j]-.5:return ids[j]
            return ids[i]
