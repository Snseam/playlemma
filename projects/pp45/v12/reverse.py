"""Lightweight opponent action likelihood. No future information or private deals at prediction."""
from functools import lru_cache
from pathlib import Path
import math,ctypes as C,subprocess,platform,hashlib
from challenge.student import H,I,M,pack,convert
BASE=Path(__file__).resolve().parents[1]
@lru_cache(1)
def lib():
    src=BASE/'v12/reverse.cpp'
    sig=hashlib.sha256(b''.join(p.read_bytes() for p in [src,BASE/'compact/fast.cpp',BASE/'challenge/encode.hpp',BASE/'challenge/rules.hpp'])).hexdigest()
    file=BASE/'v12/cache'/('reverse-'+sig[:12]+'.so')
    if not file.exists():
        import os,shutil
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix('.'+str(os.getpid())+'.tmp')
        subprocess.run([shutil.which('clang++') or 'g++','-std=c++17','-ffp-contract=off','-O3','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(file)
    mod=C.CDLL(str(file))
    mod.reverse_eval.argtypes=[I,C.POINTER(I),C.POINTER(M),I,C.POINTER(H),I,C.POINTER(C.c_float),C.POINTER(C.c_double),I]
    mod.reverse_eval.restype=I
    weights=(BASE/'compact_data/small-5.bin').read_bytes()
    return mod,(C.c_float*(len(weights)//4)).from_buffer_copy(weights)
@lru_cache(2048)
def history(z):
    return (I*len(z))(*(i for i,_ in z)),(M*len(z))(*(convert(m) for _,m in z))
def features(v,hh,last):
    mod,p=lib();a,h=history(v.history);n=len(hh);out=(C.c_double*(7*n))()
    rc=mod.reverse_eval(v.seat,a,h,len(v.history),(H*n)(*map(pack,hh)),n,p,out,last)
    if rc!=n:raise ValueError("incompatible observation")
    return out
def reweight(v,hh,old,z):
    x=features(v,hh,z['last'])
    if old is None:old=[1.]*len(hh)
    coef=[(int(k),a) for k,a in z['w'].items() if a]
    score=[math.log(max(1e-16,old[i]))+sum(x[7*i+k]*a for k,a in coef) for i in range(len(hh))]
    mx=max(score);pr=[math.exp(t-mx) for t in score]
    mix=z.get('mix',.12);scale=(1-mix)*len(pr)/sum(pr)
    return [mix+t*scale for t in pr]
