"""Calibration controls, including an alternate arithmetic path for the opponent."""
from .generate import CACHE
from .nine import decide
from functools import lru_cache
import ctypes as C

@lru_cache(maxsize=1)
def accelerated():
    from challenge import match
    lib=C.CDLL(str(CACHE/"sim-fma.so"))
    for name in ("init","legalset","evaluate"):
        f,g=getattr(lib,name),getattr(match.lib,name)
        f.argtypes=g.argtypes
        f.restype=g.restype
    lib.init(match.params)
    return lib

def optimized(v):
    from challenge import match
    lib=match.lib
    match.lib=accelerated()
    try:return match.pick(v,"K8")[0]
    finally:match.lib=lib

def short(v):return decide(v,worlds=26,top=3,prior=9,bonus=1,cut=.165)
def pilot(v):return decide(v,worlds=40,top=3,prior=9,bonus=1,cut=.125)
