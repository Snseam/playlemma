"""Native sampling preserving the original CPython MT19937 draws exactly.

Build with python -m gpu.sample_fast --build. The public sample_hands signature
and cache size match pp45.belief.sample_hands. No private cards are accepted.
"""
from argparse import ArgumentParser
from collections import Counter
import ctypes as C
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
from threading import RLock

from pp45.engine import DECK,PASS,RANKS,remove
from challenge.student import M,convert,pack

ROOT=Path(__file__).resolve().parent
LOCK=RLock()
SOURCE=r'''
#include HEADER
#include <stdexcept>
struct Check { H extra; int ours; Move target; };
struct PythonMT {
    uint32_t s[624];int at;
    PythonMT(const uint32_t* p):at(p[624]){memcpy(s,p,624*4);}
    uint32_t next(){
        if(at>=624){
            for(int i=0;i<624;i++){
                uint32_t y=(s[i]&0x80000000U)|(s[(i+1)%624]&0x7fffffffU);
                s[i]=s[(i+397)%624]^(y>>1)^((y&1)?0x9908b0dfU:0);
            }
            at=0;
        }
        uint32_t y=s[at++];y^=y>>11;y^=(y<<7)&0x9d2c5680U;
        y^=(y<<15)&0xefc60000U;y^=y>>18;return y;
    }
    uint64_t bits(int k){
        if(k<=32)return next()>>(32-k);
        uint64_t lo=next();return lo|(uint64_t(next()>>(64-k))<<32);
    }
    uint64_t below(uint64_t n){
        int k=64-__builtin_clzll(n);uint64_t v;
        do{v=bits(k);}while(v>=n);return v;
    }
};
uint64_t choose(int n,int k){
    uint64_t out=1;for(int i=1;i<=k;i++)out=out*(n-i+1)/i;return out;
}
bool consistent(H h,const Check* tests,int count){
    for(int j=0;j<count;j++){
        H all=h+tests[j].extra;
        // Existence has no dependence on legal action ordering.
        for(const auto &m:generate(all,tests[j].target.kind))
            if(allow(m,tests[j].ours,all,tests[j].target))return false;
    }
    return true;
}
extern "C" int sample_native(const int* stock,const int* caps,int n,int limit,
                    const Check* tests,int checks,const uint32_t* seed,H* out){
    try {
        if(limit<=0||n<1||n>15||checks<0)return -1;
        for(int r=0;r<13;r++)if(stock[r]<0||stock[r]>4||caps[r]<0||caps[r]>stock[r])return -2;
        int found=0;
        if(n==1){
            for(int r=0;r<13;r++)if(caps[r]&&consistent(unit(r),tests,checks))
                for(int k=0;k<stock[r];k++)out[found++]=unit(r);
            return found;
        }
        uint64_t ways[16]={1},next[16],bins[13][16][5]={};
        int lengths[13][16]={};
        for(int r=0;r<13;r++){
            for(int left=0;left<=n;left++){
                uint64_t total=0;int len=min(caps[r],left)+1;
                lengths[r][left]=len;
                for(int k=0;k<len;k++)bins[r][left][k]=total+=choose(stock[r],k)*ways[left-k];
                next[left]=total;
            }
            copy(next,next+n+1,ways);
        }
        if(!ways[n])return -3;
        PythonMT rng(seed);
        for(int attempt=0;attempt<limit*16;attempt++){
            int left=n;H hand=0;
            for(int r=12;r>=0;r--){
                int len=lengths[r][left];const uint64_t* b=bins[r][left];
                uint64_t pick=rng.below(b[len-1]);
                int k=0;while(k<len && b[k]<=pick)k++;
                hand+=k*unit(r);left-=k;if(!left)break;
            }
            if(consistent(hand,tests,checks)){
                out[found++]=hand;if(found==limit)break;
            }
        }
        return found;
    } catch(...){return -4;}
}
extern "C" int random_below(const uint32_t* seed,const uint64_t* bounds,int count,uint64_t* out){
    PythonMT rng(seed);for(int i=0;i<count;i++){
        if(!bounds[i]||bounds[i]>(1ULL<<62))return -1;
        out[i]=rng.below(bounds[i]);
    }return 0;
}
'''


class Check(C.Structure):
    _fields_=[('extra',C.c_uint64),('ours',C.c_int),('target',M)]


def build():
    header=ROOT.parent/'challenge/rules.hpp'
    source=SOURCE.replace('HEADER',json.dumps(str(header)))
    cache=ROOT/'cache'
    cache.mkdir(exist_ok=True)
    src=cache/'sample_fast.cpp'
    src.write_text(source)
    out=cache/'sample_fast.so'
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:raise RuntimeError('A C++17 compiler is required')
    subprocess.run([compiler,'-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(out)],check=True)
    _library.cache_clear()
    sample_hands.cache_clear()
    return out


@lru_cache(maxsize=1)
def _library():
    file=ROOT/'cache/sample_fast.so'
    if not file.exists():raise RuntimeError('Run python -m gpu.sample_fast --build first')
    lib=C.CDLL(str(file))
    lib.sample_native.argtypes=[C.POINTER(C.c_int),C.POINTER(C.c_int),C.c_int,C.c_int,
        C.POINTER(Check),C.c_int,C.POINTER(C.c_uint32),C.POINTER(C.c_uint64)]
    lib.sample_native.restype=C.c_int
    lib.random_below.argtypes=[C.POINTER(C.c_uint32),C.POINTER(C.c_uint64),C.c_int,C.POINTER(C.c_uint64)]
    lib.random_below.restype=C.c_int
    return lib


def decode(hand):
    return tuple(r for i,r in enumerate(RANKS) for _ in range((hand>>(3*i))&7))


@lru_cache(maxsize=512)
def sample_hands(hand,opp_n,history,seat,limit=72):
    if limit<=0 or not 1<=opp_n<=15:return ()
    unseen=remove(DECK,hand+tuple(c for _,m in history for c in m.cards))
    stock=Counter(unseen)
    caps=stock.copy()
    tests=[];later=();ours=len(hand)
    for i in range(len(history)-1,-1,-1):
        actor,move=history[i]
        if actor==seat:
            ours+=len(move.cards)
            continue
        if move==PASS:
            if not i or history[i-1][0]!=seat or history[i-1][1]==PASS:return ()
            target=history[i-1][1]
            for r in RANKS:
                if target.kind=='bomb' and r<=target.rank:continue
                bound=3
                if r>target.rank and target.kind in ('single','pair'):bound=len(target.cards)-1
                caps[r]=min(caps[r],bound-later.count(r))
            if target.kind not in ('single','pair','bomb'):
                tests.append(Check(pack(later),ours,convert(target)))
        else:
            if ours==1 and move.kind=='single':
                if later and max(later)>move.rank:return ()
                for r in RANKS:
                    if r>move.rank:caps[r]=min(caps[r],0)
            later+=move.cards
    if any(caps[r]<0 for r in RANKS) or sum(caps.values())<opp_n:return ()
    # CPython seeds and hashes the identical repr. Native begins at this exact
    # state and implements the same variable-width getrandbits rejection loop.
    state=Random(repr((hand,opp_n,history,seat))).getstate()[1]
    rng=(C.c_uint32*625)(*state)
    out=(C.c_uint64*(max(limit,len(unseen)) if opp_n==1 else limit))()
    check=(Check*len(tests))(*tests)
    with LOCK:
        n=_library().sample_native((C.c_int*13)(*(stock[r] for r in RANKS)),
            (C.c_int*13)(*(caps[r] for r in RANKS)),opp_n,limit,check,len(tests),rng,out)
    if n<0:raise ArithmeticError(f'Native sample failure {n}')
    return tuple(decode(out[i]) for i in range(n))


def batch_sample(views,limit=72):
    return [sample_hands(v.hand,v.opp_n,v.history,v.seat,limit) for v in views]


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    if args.build:print(build())
    else:ap.print_help()
