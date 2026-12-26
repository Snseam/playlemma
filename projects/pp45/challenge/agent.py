"""V7. Search with a public-history posterior and short-ending solver."""
import ctypes as C
from math import exp
from .student import Student, ROOT, M, I, H, F, convert, pack
from pp45.engine import PASS
from pp45.belief import sample_hands
from phase2.late import solve


class Agent(Student):
    def __init__(self,file):
        super().__init__(file)
        self.prob=C.CDLL(str(ROOT/"cache"/"posterior.so"))
        self.prob.set_student.argtypes=[C.POINTER(C.c_float),I]
        self.prob.set_student.restype=I
        self.prob.likelihood.argtypes=[I,C.POINTER(M),I,C.POINTER(H),F,I,C.POINTER(F)]
        self.prob.likelihood.restype=None

    def logp(self,v,hands,temp,length):
        moves=(M*len(v.history))(*(convert(m) for _,m in v.history))
        hh=(H*len(hands))(*map(pack,hands))
        scores=(F*len(hands))()
        if not self.prob.set_student(self.params,len(self.params)):raise ValueError("model")
        self.prob.likelihood(len(moves),moves,len(hands),hh,temp,length,scores)
        return list(scores)

    def weights(self,v,hands,temp,length,power):
        if power<=0 or not any(a!=v.seat and m!=PASS for a,m in v.history):
            return [1/len(hands)]*len(hands)
        logs=self.logp(v,hands,temp,length)
        peak=max(logs)
        w=[exp(power*(p-peak)) for p in logs]
        total=sum(w)
        return [.88*p/total+.12/len(hands) for p in w]

    def choose(self,v,worlds=128,top=8,bonus=3.,prior=3.,temp=.052,length=3,power=.60,late=True):
        if len(v.actions)==1:return 0
        if late and v.opp_n in (2,3) and len(v.hand)<=3:
            scores=solve(v)
            if scores:return max(range(len(v.actions)),key=lambda i:scores[v.actions[i]])
        if not worlds or v.opp_n==1 or any(v.hand==m.cards for m in v.actions):
            return super().choose(v,worlds,top,bonus,prior)
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if not hh:return super().choose(v,0,top,bonus,prior)
        q,rows,_=self.infer(v,hh,top)
        weights=self.weights(v,hh,temp,length,power)
        def value(i):
            s,w=rows[i]
            return sum(z*(a+bonus*b) for a,b,z in zip(s,w,weights))+prior*q[i],q[i]
        return max(rows,key=value)
