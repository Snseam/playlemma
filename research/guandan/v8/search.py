"""Approximate information-set rollouts for an independent GD108 single deal."""
import ctypes as c
import hashlib

import numpy as np
from engines.guandan.endgame import solve
from .native import pack, decode, model, buffer
from .inference import build, ptr, integer

class Search:
    def __init__(self,path,samples=24,beta=.62,anchor=1.0,*,broad=False,critic=False):
        self.samples=abs(samples)
        self.broad=broad or samples<0
        self.critic=None
        if critic:
            self.critic=np.fromfile(path.parent/"return.bin",dtype="<f4")
            if self.critic.size!=22054 or not np.isfinite(self.critic).all():
                raise ValueError("invalid value model")
        self.beta=beta
        self.anchor=anchor
        self.weights=model(path)
        self.belief=np.fromfile(path.parent/'belief.bin',dtype='<f4')
        if not 1<=abs(samples)<=1024 or self.belief.size!=48 or not np.isfinite(self.belief).all():
            raise ValueError('invalid search parameters')
        self.lib=build('search.cpp')
        self.lib.search.argtypes=[ptr,ptr,integer,integer,ptr,integer,ptr,integer,ptr,
                                  integer,c.c_float,c.c_float,c.c_uint64,ptr,ptr,ptr,integer]
        self.changed=self.rollouts=self.proofs=0

    def __call__(self,obs):
        if obs.tribute or obs.resisted:
            raise ValueError('independent deals only')
        if len(obs.moves)==1:
            return 0
        if len(obs.order)==2:
            cert=solve(obs,max_cards=16,max_nodes=12000)
            if cert:
                self.proofs+=1
                return cert.best[0]
        start=obs.history[0][0] if obs.history else obs.seat
        past=b''.join(pack(m) for s,m in obs.history)
        cards=bytes(obs.hand)
        # Identical information sets always use the same random numbers.
        key=hashlib.blake2b(bytes([start,obs.level,obs.seat])+cards+past,digest_size=8).digest()
        out=c.create_string_buffer(14)
        info=(integer*2)()
        report=(c.c_float*3)()
        result=self.lib.search(buffer(self.weights),buffer(self.belief),obs.level,start,past,
            len(obs.history),cards,len(cards),out,self.samples,self.beta,self.anchor,
            int.from_bytes(key,'little') or 1,info,report,
            None if self.critic is None else buffer(self.critic),int(self.broad))
        if result!=0:
            raise ValueError('observation disagrees with public history')
        self.changed+=info[0]
        self.rollouts+=info[1]
        return obs.moves.index(decode(out.raw))
