"""Short PP45 information-set response, using only the mover's public View.

choose(view, bonus=3.) returns a legal action index, or None outside budget.
Against one card it is exact under the physical prior conditioned on public
legality. For 2/3 cards it responds optimally to the frozen style-1 policy,
subject to conservative deterministic budgets. choose uses 64 worlds/512 nodes
for two cards and 32 worlds/512 nodes for three. analyze defaults to a wider
128-world/2048-node diagnostic limit. No behavior likelihood is used.
"""
from functools import lru_cache
from hashlib import sha256
import ctypes as C
import json
import math
from pathlib import Path
import shutil
import subprocess
from pp45.engine import DECK
from challenge.student import M,pack,convert
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'


def build():
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:raise RuntimeError('C++17 compiler required')
    CACHE.mkdir(exist_ok=True,parents=True)
    sources=[ROOT/'ending.cpp',ROOT.parent/'challenge/rules.hpp']
    plan=dict(compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],
              sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in sources})
    out=CACHE/'ending.so';meta=CACHE/'ending-build.json'
    if not out.exists() or not meta.exists() or json.loads(meta.read_text())!=plan:
        tmp=out.with_suffix('.tmp')
        subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(sources[0]),'-o',str(tmp)],check=True)
        tmp.replace(out);meta.write_text(json.dumps(plan,indent=2)+'\n')
    _library.cache_clear()
    return out

@lru_cache(maxsize=1)
def _library():
    path=CACHE/'ending.so'
    if not path.exists():build()
    lib=C.CDLL(str(path));I=C.c_int;H=C.c_uint64
    lib.ending.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,I,C.POINTER(M),I,C.c_double,I,I,C.POINTER(C.c_double),C.POINTER(I)]
    lib.ending.restype=I
    return lib

@lru_cache(maxsize=2048)
def _history(history):
    n=len(history)
    moves=(M*n)(*(convert(m) for _,m in history))
    actors=(C.c_int*n)(*(p for p,_ in history))
    return sum(pack(m.cards) for _,m in history),actors,moves


def analyze(v,bonus=3.,max_worlds=128,node_budget=2048):
    if v.opp_n not in (1,2,3) or not 1<=len(v.hand)<=(8 if v.opp_n==1 else 5) or not v.actions:
        return dict(choice=None,reason='outside-domain',scores=None,worlds=0,nodes=0)
    if not math.isfinite(bonus) or bonus<0:raise ValueError('bonus must be finite and nonnegative')
    if max_worlds<1 or node_budget<1:raise ValueError('positive budgets required')
    n=len(v.actions);values=(C.c_double*n)();stats=(C.c_int*3)();actions=(M*n)(*(convert(m) for m in v.actions))
    played,actors,history=_history(v.history)
    unseen=pack(DECK)-pack(v.hand)-played
    if not v.history and v.target:unseen-=pack(v.target.cards)
    idx=_library().ending(pack(v.hand),unseen,v.opp_n,convert(v.target),actors,history,len(v.history),v.seat,
                          actions,n,float(bonus),max_worlds,node_budget,values,stats)
    reasons={-1:'outside-domain',-2:'inconsistent-history',-3:'world-budget',-4:'node-budget'}
    return dict(choice=idx if idx>=0 else None,reason='exact-singleton' if idx>=0 and v.opp_n==1 else 'fixed-policy-response' if idx>=0 else reasons.get(idx,'error'),
                scores=list(values) if idx>=0 else None,worlds=stats[0],nodes=stats[1])


def choose(v,bonus=3.):
    if v.opp_n not in (1,2,3) or not 1<=len(v.hand)<=(8 if v.opp_n==1 else 5) or not v.actions:return None
    if len(v.actions)==1:return 0
    worlds,nodes=(128,2048) if v.opp_n==1 else (64,512) if v.opp_n==2 else (32,512)
    return analyze(v,bonus,max_worlds=worlds,node_budget=nodes)['choice']
