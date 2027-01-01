"""Collect paired alternative continuations under a mixture of fixed policies."""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
from time import perf_counter

from .build import BASE, CACHE, PARENTS, ROOT, PTR, INT, build, digest, prior, sources

def main(name,seed,count,suite):
    lib=build('collect')
    weights=prior()
    lib.collect.argtypes=[PTR,ct.c_uint64,INT,INT,PTR,PTR]
    width=lib.row_size()
    out=ct.create_string_buffer(width*48*16)
    counters=(INT*19)()
    folder=CACHE/name
    folder.mkdir(exist_ok=False)
    start=perf_counter()
    meta=dict(utc=datetime.now(timezone.utc).isoformat(),seed=seed,deals=count,suite=suite,
              sources=sources('collect'),builder=digest(BASE/'build.py'),width=width,
              weights={str(k.relative_to(ROOT)):digest(k) for k in PARENTS},
              generator=digest(BASE/'generate.py'))
    path=folder/'samples.bin'
    n=0
    with path.open('xb') as f:
        for i in range(0,count,16):
            size=min(16,count-i)
            k=lib.collect(weights,seed+i,size,suite,out,counters)
            if not 0<k<=size*48:
                raise ValueError(k)
            f.write(out[:width*k])
            n+=k
            if i==0 or (i+size)%512==0 or i+size==count:
                f.flush()
                print(name,i+size,n,list(counters)[-3:],round(perf_counter()-start,3),flush=True)
    meta.update(seconds=perf_counter()-start,sha256=digest(path),pairs=n,
                deals_by_style=list(counters)[:8],pairs_by_style=list(counters)[8:16],
                different_returns=counters[16],different_winner=counters[17],different_control=counters[18])
    (folder/'samples.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('seed',type=int)
    p.add_argument('deals',type=int)
    p.add_argument('--suite',type=int,default=-1)
    a=p.parse_args()
    main(a.name,a.seed,a.deals,a.suite)
