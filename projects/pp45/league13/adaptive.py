"""Separate follow-up: require models to agree when legality and behavior ranges diverge."""
from .player import League
from v13.ending import worlds
from pp45.player import View
import numpy as np
class Adaptive(League):
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('live view required')
        if len(v.actions)==1:return 0
        if max(len(v.hand),v.opp_n)>3 or v.opp_n==1:return self.base(v)
        new=super().__call__(v)
        if v.actions[new].cards==v.hand:return new
        old=self.base(v)
        if new==old:return old
        hands,counts=zip(*worlds(v))
        mass=np.array(counts,float);mass/=mass.sum()
        post=mass*self.base.weights(v,hands);post/=post.sum()
        tv=float(np.abs(post-mass).sum()/2)
        return old if tv>=.25 else new
