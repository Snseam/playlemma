"""V13 hybrid. Evaluate the frozen trunk, then trainable conditional ranges and small exact trees."""
from .player import *
class Hybrid(Response):
    def __init__(self,early=0.,late=.91,bonus=.35,limit=6):
        super().__init__(limit=limit)
        self.early,self.late,self.reward=early,late,bonus
        self.fast=Posterior(D/'fast/best.npz',read(D/'fast/report.json')['sha'])
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('public View required')
        with LOCK:
            if len(v.actions)==1:return 0
            if v.opp_n>self.limit and (not self.early or v.opp_n==15):
                self.counts['trunk']+=1
                return deep.choose(v)
            i=finish(v,True)
            if i is not None:return i
            if v.opp_n<=2 and len(v.hand)<=3 or v.opp_n==1:return super().__call__(v)
            z=self.phase['late' if v.opp_n<=6 else 'follow' if v.target else 'renew']
            q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,z['top'],z['cut'],0)
            if len(ids)==1:return ids[0]
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,z['n'])
            if not hh:return ids[0]
            if not self.roller.lib.fast11_init(self.light.ctypes.data_as(C.POINTER(C.c_float)),len(self.light)):raise ValueError('rollout')
            self.counts['rollouts']+=len(hh)*len(ids)
            if v.opp_n<=self.limit:
                self.counts['response']+=1
                # Score the full range online for <=3; use fast T4 weights for larger hands.
                if v.opp_n<=3:
                    unique,inv=np.unique(np.asarray(hh),axis=0,return_inverse=True)
                    x=evidence(v,[tuple(a) for a in unique.tolist()])
                    t=(x@self.beta['late'])[inv.ravel()]*self.late
                else:t=self.fast.logits(features(v,hh)).astype(float)*self.late
                bonus=self.reward
            else:
                t=self.fast.logits(features(v,hh)).astype(float)*self.early;bonus=2.
            w=np.exp(t-t.max());w=.07+.93*w/w.mean()
            rows=self.roller.evaluate(v,ids,hh)
            vals=[w@(np.array(a)+bonus*np.array(b))/len(hh)+z['prior']*q[i] for i,(a,b) in zip(ids,rows)]
            return ids[max(range(len(ids)),key=lambda j:(vals[j],q[ids[j]]))]

class Specialist(Hybrid):
    """Keep the early-game baseline fixed. Deviate only against <=3 remaining cards."""
    def __init__(self):
        super().__init__(limit=3,bonus=0.)
    def weights(self,v,hands):
        full=evidence(v,hands)@self.beta['late']
        fast=self.fast.logits(features(v,hands))
        z=.84*full+.12*fast
        u=np.exp(z-z.max());return .02+.98*u/u.mean()
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('public View required')
        if v.opp_n!=3 and not (v.opp_n==2 and len(v.hand)>3):return super().__call__(v)
        with LOCK:
            if len(v.actions)==1:return 0
            direct=finish(v,True)
            if direct is not None:return direct
            q=self.root.infer(v,(),0)[0];ids=shortlist(v,q,6,.205,0)
            if len(ids)<2:return ids[0]
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,576)
            if not hh:return ids[0]
            unique,inv=np.unique(np.asarray(hh),axis=0,return_inverse=True)
            unique=[tuple(a) for a in unique.tolist()]
            w=self.weights(v,unique)[inv.ravel()];w/=w.sum()
            if not self.roller.lib.fast11_init(self.light.ctypes.data_as(C.POINTER(C.c_float)),len(self.light)):raise ValueError('roller')
            r=self.roller.evaluate(v,ids,unique)
            vals=[w@np.asarray(a)[inv.ravel()]+2*q[i] for i,(a,b) in zip(ids,r)]
            self.counts['response']+=1;self.counts['rollouts']+=len(ids)*len(unique)
            return ids[max(range(len(ids)),key=lambda j:(vals[j],q[ids[j]]))]
