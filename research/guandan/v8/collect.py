"""Paired outcomes, from the independent actor's own deals only."""
import ctypes as c
import json
import time
import numpy as np
from .native import BASE, CACHE, buffer, digest, model
from .inference import build, ptr, integer

def collect(folder,seed=88500123,count=41600):
    started=time.monotonic()
    lib=build('counter.cpp')
    lib.pairs.argtypes=[ptr,c.c_uint64,integer,ptr]
    path=folder/'actor-2000.bin'
    actor=model(path)
    meta=dict(source={k:digest(BASE/k) for k in ('collect.py','counter.cpp','counter.hpp')},
              seed=seed,actor=digest(path),counts=[count,count//10])
    for i,deals in enumerate(meta['counts']):
        dest=folder/('valid.f32' if i else 'train.f32')
        n=0
        with dest.open('xb') as f:
            for offset in range(0,deals,256):
                size=min(256,deals-offset)
                x=np.empty((16*size,322),'f')
                k=lib.pairs(buffer(actor),seed+i*100000+offset,size,buffer(x))
                x[:k].tofile(f)
                n+=k
        meta[dest.name]=dict(samples=n,hash=digest(dest))
        print(dest.name,n,round(time.monotonic()-started,2),flush=True)
    meta['elapsed']=time.monotonic()-started
    (folder/'counter.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    collect(CACHE/'a1')
