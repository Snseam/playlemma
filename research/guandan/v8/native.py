"""CPU actor for V8. This module has no opponent or benchmark imports."""
from pathlib import Path
import ctypes as c
from functools import cache, lru_cache
import hashlib
import json
import subprocess
import sys

import numpy as np
from projects.guandan.cards import Move

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
CACHE = BASE.parent / 'cache/v8'
SOURCES = ['cards.hpp','policy.hpp','selfplay.cpp']
KINDS = ('pass','single','pair','triple','house','straight','pairs','triples','bomb','flush','kings')
PARAMS = 64*16 + 16 + 64
ptr = c.c_void_p
integer = c.c_int

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source_id():
    return {name: digest(BASE/name) for name in SOURCES}

@cache
def library():
    CACHE.mkdir(parents=True,exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(source_id()).encode()).hexdigest()[:16]
    dest = CACHE/(fingerprint+'.so')
    if not dest.is_file():
        import os
        tmp = CACHE/f'{fingerprint}.{os.getpid()}.so'
        subprocess.run(['clang++','-std=c++20','-O3','-march=native','-Wall','-Wextra',
                        '-fPIC','-shared',str(BASE/'selfplay.cpp'),'-o',str(tmp)],check=True)
        tmp.replace(dest)
    lib = c.CDLL(str(dest))
    lib.selfplay.argtypes = [ptr,c.c_uint64,integer,c.c_float,ptr,ptr]
    lib.compare.argtypes = [ptr,ptr,c.c_uint64,integer,ptr]
    lib.select_native.argtypes = [ptr,integer,integer,ptr,integer,ptr,integer,ptr,ptr,ptr]
    return lib

def buffer(x):
    return x.ctypes.data

def model(path):
    if path is None:
        return np.zeros(PARAMS,dtype=np.float32)
    weights = np.fromfile(path,dtype='<f4')
    if weights.size != PARAMS or not np.isfinite(weights).all():
        raise ValueError('Invalid V8 model.')
    return weights

@lru_cache(maxsize=8192)
def pack(m):
    return bytes((KINDS.index(m.kind),m.rank,m.pair,len(m.cards),*m.cards)).ljust(14,b'\x00')

def decode(row):
    k,r,p,n = row[:4]
    return Move(KINDS[k],tuple(row[4:4+n]),r,p)

class Actor:
    def __init__(self,path=None):
        self.weights = model(path)
        self.lib = library()
        self.output = c.create_string_buffer(512*14)
        self.logits = (c.c_float*512)()
        self.count = integer()

    def rank(self,obs):
        if obs.tribute or obs.resisted or not (1<=len(obs.hand)<=27):
            raise ValueError('V8 supports GD108 single deals only.')
        start = obs.history[0][0] if obs.history else obs.seat
        history = b''.join(pack(m) for s,m in obs.history)
        choice = self.lib.select_native(buffer(self.weights),obs.level,start,history,
            len(obs.history),bytes(obs.hand),len(obs.hand),self.output,self.logits,c.byref(self.count))
        if not 0<=choice<self.count.value<=512:
            raise ValueError('native/referee mismatch')
        return choice

    def __call__(self,obs):
        if len(obs.moves)==1:
            return 0
        i=self.rank(obs)
        return obs.moves.index(decode(self.output[14*i:14*i+14]))

def duel(a,b,seed,deals):
    result=np.zeros((deals,2),np.int32)
    library().compare(buffer(a),buffer(b),seed,deals,buffer(result))
    return result
