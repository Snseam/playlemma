"""Deterministic V9. Only GD108-v1 observations cross the policy boundary."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import math
from projects.guandan.cards import Move
from .build import BENCH, INT, PTR, library

KINDS = ('pass','single','pair','triple','house','straight','pairs','triples','bomb','flush','kings')
DEFAULT = BENCH/'policy.bin'

@lru_cache(maxsize=8192)
def encode(m):
    if len(m.cards)>10:
        raise ValueError('too many cards')
    return bytes((KINDS.index(m.kind),m.rank,m.pair,len(m.cards),*m.cards)).ljust(14,b'\x00')

def decode(b):
    k,r,p,n=b[:4]
    return Move(KINDS[k],tuple(b[4:4+n]),r,p)

class Student:
    def __init__(self,path=DEFAULT):
        self.lib=library('student')
        self.params=path if isinstance(path,bytes) else Path(path).read_bytes()
        if (len(self.params)!=self.lib.parameter_bytes() or
                not all(map(math.isfinite,memoryview(self.params).cast("f")))):
            raise ValueError('invalid policy')
        self.lib.infer.argtypes=[PTR,INT,INT,PTR,INT,PTR,INT,INT,PTR,PTR,PTR,PTR]

    def rank(self,obs,features=None):
        if obs.tribute or obs.resisted:
            raise ValueError('independent deals only')
        out=ct.create_string_buffer(8*14)
        scores=(ct.c_float*8)()
        size=INT()
        history=b''.join(encode(m) for _,m in obs.history)
        start=obs.history[0][0] if obs.history else obs.seat
        best=self.lib.infer(self.params,obs.level,start,history,len(obs.history),bytes(obs.hand),
                            len(obs.hand),obs.seat,out,scores,ct.byref(size),features)
        if not 0<=best<size.value<=8:
            raise ValueError(('V9 observation mismatch',best,size.value))
        return best,out.raw,scores[:size.value]

    def __call__(self,obs):
        if obs.tribute or obs.resisted:
            raise ValueError('independent deals only')
        if len(obs.moves)==1:
            return 0
        i,buf,_=self.rank(obs)
        return obs.moves.index(decode(buf[14*i:14*i+14]))

