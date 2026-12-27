"""V9 submission. Two independent residual networks share the frozen V8 prior."""
from .build import BENCH
from .policy import Student, DEFAULT, decode

SECOND = BENCH/'s2/net-11.bin'
PRIOR_BYTES = (1104+22054)*4

class Player:
    def __init__(self, primary=DEFAULT, secondary=SECOND):
        self.first=Student(primary)
        params=self.first.params
        self.second=Student(params[:PRIOR_BYTES]+secondary.read_bytes()+params[-20:])

    def rank(self,obs,features=None):
        idx,buf,scores=self.first.rank(obs,features)
        if len(scores)==1:
            return idx,buf,scores
        _,other,values=self.second.rank(obs)
        if other!=buf or len(values)!=len(scores):
            raise ValueError('the two heads must rank the same candidates')
        mean=[(a+b)*.5 for a,b in zip(scores,values,strict=True)]
        return mean.index(max(mean)),buf,mean

    def __call__(self,obs):
        if obs.tribute or obs.resisted:
            raise ValueError('independent deals only')
        if len(obs.moves)==1:
            return 0
        i,buf,_=self.rank(obs)
        return obs.moves.index(decode(buf[14*i:14*i+14]))
