import ctypes as C
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import subprocess,os,json,numpy as np
from v12.reverse import history
from challenge.student import H,I,M,pack
from v11.filter import Posterior
from v11.posterior import features
from v12.deep import spec
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'v13_data'
def read(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
@lru_cache(None)
def model():
    src=ROOT/'v13/features.cpp'
    sig=sha256(b''.join((ROOT/f).read_bytes() for f in ['v13/features.cpp','challenge/student.cpp','compact/fast.cpp','challenge/encode.hpp','challenge/rules.hpp'])).hexdigest()
    lib=ROOT/'v13/cache'/('features-'+sig[:15]+'.so');lib.parent.mkdir(exist_ok=True)
    if not lib.exists():
        tmp=lib.with_suffix('.%d.so'%os.getpid())
        subprocess.run(['clang++','-O3','-shared','-fPIC','-std=c++17','-ffp-contract=off',str(src),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    mod=C.CDLL(str(lib));mod.evidence.argtypes=[I,C.POINTER(I),C.POINTER(M),I,C.POINTER(H),I,C.c_void_p,C.c_void_p,C.c_void_p]
    cfg=spec()['matches'][0]['first']
    def net(name,key):
        p=ROOT/cfg[name]
        if digest(p)!=cfg[key]:raise ValueError(name)
        return np.fromfile(p,dtype='<f4')
    base=read(ROOT/'v11_data/selected/player.json')
    return mod,net('root','sha256'),net('roller','roller_sha'),Posterior(ROOT/base['filter'],base['filter_sha'])
def evidence(v,hands):
    lib,r,l,post=model()
    n=len(hands);raw=np.empty((n,24));a,h=history(v.history)
    if lib.evidence(v.seat,a,h,len(v.history),(H*n)(*map(pack,hands)),n,r.ctypes.data,l.ctypes.data,raw.ctypes.data)!=n:
        raise ValueError('illegal observation')
    y=post.logits(features(v,hands))
    return np.column_stack([y,raw])
