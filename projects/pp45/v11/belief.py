"""Low-variance public-information hand sampling.

Uniformity refers to each individual world's physical-card subset marginal.
Worlds are deliberately dependent. Balancing conditions on no private cards.
Balanced physical-card frequencies reduce linear count variance. The observed
nonlinear continuation variance and ranking effects must be evaluated separately.
Forced-pass and one-card constraints delegate to the existing exact sampler.
"""
from functools import lru_cache
from pathlib import Path
from random import Random
import ctypes as C
import shutil
import subprocess
from pp45.engine import DECK,PASS,RANKS,remove
from pp45.player import View
from gpu.sample_fast import sample_hands as exact

ROOT=Path(__file__).resolve().parent
METHODS={'independent':0,'complement':1,'cyclic':2,'balanced':3,'stratified':4,'royal':5}
DEFAULT='balanced'


def build():
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:raise RuntimeError('C++17 compiler required')
    folder=ROOT/'cache';folder.mkdir(exist_ok=True)
    out=folder/'belief.so'
    subprocess.run([compiler,'-std=c++17','-O3','-shared','-fPIC',str(ROOT/'belief.cpp'),'-o',str(out)],check=True)
    _lib.cache_clear();_sample.cache_clear();return out


@lru_cache(maxsize=1)
def _lib():
    path=ROOT/'cache'/'belief.so'
    if not path.exists():build()
    lib=C.CDLL(str(path))
    lib.belief_sample.argtypes=[C.POINTER(C.c_int),C.c_int,C.c_int,C.c_int,C.c_int,C.c_uint64,C.POINTER(C.c_uint64)]
    lib.belief_sample.restype=C.c_int
    return lib


def decode(h):return tuple(r for j,r in enumerate(RANKS) for _ in range((h>>(3*j))&7))


@lru_cache(maxsize=512)
def _sample(hand,opp_n,history,seat,n,method,replicate):
    if n<=0 or not 1<=opp_n<=15:return ()
    # Current own count one is sufficient to guard all past highest-single
    # constraints. Counts only decrease, so own count >1 excludes those events.
    if opp_n==1 or len(hand)==1 or any(p!=seat and m==PASS for p,m in history):
        return exact(hand,opp_n,history,seat,n)
    unseen=remove(DECK,hand+tuple(c for _,m in history for c in m.cards))
    if len(unseen)!=opp_n+15:return exact(hand,opp_n,history,seat,n)
    ranks=tuple(RANKS.index(r) for r in unseen)
    seed=Random(repr((hand,opp_n,history,seat,'v11-belief',replicate))).getrandbits(64)
    out=(C.c_uint64*n)()
    found=_lib().belief_sample((C.c_int*len(ranks))(*ranks),len(ranks),opp_n,n,METHODS[method],seed,out)
    if found!=n:raise ArithmeticError(f'Native sampler rejected public input ({found})')
    return tuple(decode(h) for h in out)


def sample(v,n,*,method=DEFAULT,replicate=0):
    """Return sorted hypothetical hands using only the supplied public View."""
    if not isinstance(v,View):raise ValueError('Expected public View')
    if type(n)is not int or n>65536:raise ValueError('n must be an integer <=65536')
    if method not in METHODS:raise ValueError('Unknown sampling method')
    return _sample(v.hand,v.opp_n,v.history,v.seat,n,method,replicate)


if __name__=='__main__':print(build())
