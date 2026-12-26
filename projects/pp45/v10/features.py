"""Fast public PP45 observations for V10.

encode(view, indices=None) returns contiguous float32 arrays with shapes
(13,16), (min(len(history),32),64), (32,), (len(indices or actions),128).
History is oldest-to-newest among the most recent 32 events, with no padding.
Only current own cards, public history, opposing count and legal moves enter.
"""
from __future__ import annotations
import ctypes as C
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import numpy as np
from pp45.engine import DECK,remove
from pp45.player import View
from challenge.student import M,pack,convert,information

ROOT=Path(__file__).resolve().parent
RANK_SHAPE=(13,16)
HISTORY_MAX=32
HISTORY_DIM=64
GLOBAL_DIM=32
ACTION_DIM=128
FloatPointer=C.POINTER(C.c_float)
IntPointer=C.POINTER(C.c_int)
MovePointer=C.POINTER(M)

RANK_FEATURES=('deck_capacity/4','absolute_rank/12','is_two','own_count/4','unseen_count/4',
 'own_played_count/4','opponent_played_count/4','target_count/4','opponent_hard_cap/4',
 'opponent_can_hold_rank','own_pass_single_threshold_exceeded','opponent_pass_single_threshold_exceeded',
 'opponent_pass_pair_threshold_exceeded','opponent_can_hold_bomb','own_bomb','own_highest_rank')
# Counts are physical-card multiplicities. Hard caps follow single/pair passes,
# bomb availability and highest-single behavior when the opposing player reports
# one card. Compound forced passes also remain present in the history stream.

class Input(C.Structure):
    _fields_=[('hand',C.c_uint64),('unseen',C.c_uint64),('enemy',C.c_int),('target',M),
        ('pass16',IntPointer),('actors',IntPointer),('history',MovePointer),
        ('history_n',C.c_int),('seat',C.c_int),('actions',MovePointer),('action_n',C.c_int)]

class Output(C.Structure):
    _fields_=[('ranks',FloatPointer),('history_x',FloatPointer),('global_x',FloatPointer),('actions',FloatPointer)]


def build():
    compiler=shutil.which('clang++') or shutil.which('g++')
    if compiler is None:raise RuntimeError('C++17 compiler required')
    out=ROOT/'cache'/'features.so'
    out.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                    str(ROOT/'features.cpp'),'-o',str(out)],check=True)
    _lib.cache_clear()
    return out


@lru_cache(maxsize=1)
def _lib():
    path=ROOT/'cache'/'features.so'
    if not path.exists():build()
    lib=C.CDLL(str(path))
    lib.v10_encode.argtypes=[C.POINTER(Input),C.POINTER(Output)]
    lib.v10_encode.restype=C.c_int
    lib.v10_encode_batch.argtypes=[C.POINTER(Input),C.POINTER(Output),C.c_int]
    lib.v10_encode_batch.restype=C.c_int
    return lib


def _prepare(view,indices):
    if not isinstance(view,View) or not 1<=view.opp_n<=15:raise ValueError('Expected a nonterminal public PP45 View')
    if len(view.history)>80 or view.seat not in (0,1):raise ValueError('Invalid public history or seat')
    ids=tuple(range(len(view.actions))) if indices is None else tuple(indices)
    if len(ids)>8192 or any(type(i)is not int or not 0<=i<len(view.actions) for i in ids):
        raise ValueError('Invalid action indices')
    if any(p not in(0,1) for p,_ in view.history):raise ValueError('Invalid history actor')
    seen=view.hand+tuple(c for _,m in view.history for c in m.cards)
    unseen=remove(DECK,seen)
    acts=(M*len(ids))(*(convert(view.actions[i]) for i in ids))
    n=len(view.history)
    hist=(M*n)(*(convert(m) for _,m in view.history))
    actors=(C.c_int*n)(*(p for p,_ in view.history))
    info=(C.c_int*16)(*information(view))
    arrays=(np.empty(RANK_SHAPE,dtype=np.float32),np.empty((min(n,32),64),dtype=np.float32),
            np.empty(32,dtype=np.float32),np.empty((len(ids),128),dtype=np.float32))
    data=Input(pack(view.hand),pack(unseen),view.opp_n,convert(view.target),info,actors,hist,n,view.seat,acts,len(ids))
    output=Output(*(a.ctypes.data_as(FloatPointer) for a in arrays))
    return data,output,arrays,(acts,hist,actors,info)


def encode(view,indices=None):
    """One public view. Optional indices preserve caller order, including repeats."""
    data,out,arrays,keep=_prepare(view,indices)
    if _lib().v10_encode(C.byref(data),C.byref(out)):
        raise ValueError('Native encoder rejected input')
    return arrays


def encode_many(views,indices=None):
    """Batch native entry. Returns the same four arrays for every input view."""
    views=list(views)
    lists=[None]*len(views) if indices is None else list(indices)
    if len(lists)!=len(views):raise ValueError('One index list per view is required')
    if not views:return []
    rows=[_prepare(v,i) for v,i in zip(views,lists,strict=True)]
    inputs=(Input*len(rows))(*(r[0] for r in rows))
    outputs=(Output*len(rows))(*(r[1] for r in rows))
    status=_lib().v10_encode_batch(inputs,outputs,len(rows))
    if status:raise ValueError(f'Native batch encoder rejected item {status-1}')
    return [r[2] for r in rows]


if __name__=='__main__':
    from pp45.engine import deal
    print(build())
    v=View.from_state(deal(131173008))
    print([a.shape for a in encode(v)])
