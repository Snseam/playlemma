"""Counterfactual public observations for range learning and inference."""
import ctypes as C
import hashlib, os, subprocess, shutil
from pathlib import Path
from functools import lru_cache
import numpy as np
from challenge.student import H,I,M,pack,convert
from v11.posterior import features
from gpu.sample_fast import sample_hands
from pp45.engine import deal
from pp45.player import View
BASE=Path(__file__).resolve().parents[1]
D=BASE/'v14_data'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@lru_cache(1)
def lib():
    src=BASE/'v14/history.cpp'
    code=''.join(sha(BASE/f) for f in ('v14/history.cpp','v12/accelerator.cpp','compact/fast.cpp','challenge/encode.hpp','challenge/rules.hpp'))
    folder=D/'cache';folder.mkdir(exist_ok=True,parents=True)
    so=folder/('signal-'+hashlib.sha256(code.encode()).hexdigest()[:16]+'.so')
    if not so.exists():
        tmp=so.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run([shutil.which('clang++') or 'g++','-O3','-ffp-contract=off','-std=c++17','-fvisibility=hidden','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,so)
    mod=C.CDLL(str(so));mod.fast11_init.argtypes=[C.c_void_p,I]
    buf=np.fromfile(BASE/'v12_data/roller/e11.bin','<f4')
    assert mod.fast11_init(buf.ctypes.data,len(buf))
    mod.signals.argtypes=[I,C.POINTER(I),C.POINTER(M),I,C.POINTER(H),I,C.c_void_p]
    return mod

def encode(v,hands):
    n=len(hands);k=len(v.history)
    parts=np.zeros((n,48),'f4')
    who=(I*k)(*(i for i,_ in v.history))
    past=(M*k)(*(convert(a) for _,a in v.history))
    if lib().signals(v.seat,who,past,k,(H*n)(*map(pack,hands)),n,parts.ctypes.data)!=n:
        raise ValueError('invalid hypothetical hand')
    return np.column_stack((features(v,hands),parts))

def records(games, both=False):
    data=[];meta=[]
    for g in games:
        s=deal(g['seed'])
        for a in g['steps']:
            v=View.from_state(s)
            if ((both or v.seat!=g['seat']) and 2<=v.opp_n<=12 and len(v.actions)>1
                and not any(m.cards==v.hand for m in v.actions)):
                hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,31)
                if len(hh)==31:
                    data.append(encode(v,(s.hands[1-v.seat],)+hh))
                    meta.append((g['seed'],v.opp_n,len(v.hand),len(v.history)))
            s=s.play(v.actions[a])
        assert s.winner==g['winner'] and s.scores[g['seat']]==g['score']
    return np.asarray(data,dtype='f4'),np.asarray(meta,dtype='i4')
