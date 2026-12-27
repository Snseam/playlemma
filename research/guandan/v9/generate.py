"""Offline comparison labels from only the three local V8 checkpoints."""
import argparse
import ctypes as ct
import json
from time import perf_counter
from datetime import datetime, timezone
from .build import BASE, CACHE, PARENT, library, sources, digest, PTR, INT

def generate(name, seed, deals, budget):
    start=perf_counter()
    folder=CACHE/name
    folder.mkdir(exist_ok=False)
    paths=[PARENT/n for n in ('actor-2000.bin','belief.bin','return.bin')]
    weights=[p.read_bytes() for p in paths]
    assert list(map(len,weights))==[4416,192,88216]
    lib=library('teacher')
    lib.teaching.argtypes=[PTR,PTR,PTR,ct.c_uint64,INT,INT,PTR,PTR]
    size=lib.record_bytes()
    buffer=ct.create_string_buffer(size*96*16)
    meta=dict(utc=datetime.now(timezone.utc).isoformat(),seed=seed,deals=deals,budget=budget,
              weights={p.name:digest(p) for p in paths},source=sources('teacher'),
              generator=digest(BASE/'generate.py'),builder=digest(BASE/'build.py'),width=size)
    (folder/'plan.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('start',name,deals,seed,budget,'bytes',size,flush=True)
    stats=(INT*6)()
    total=0
    path=folder/'rows.bin'
    with path.open('xb') as f:
        for i in range(0,deals,16):
            k=min(16,deals-i)
            n=lib.teaching(*weights,seed+i,k,budget,buffer,stats)
            if not 0<n<=96*k:
                raise RuntimeError('invalid sample count')
            f.write(buffer[:size*n])
            total+=n
            if not i or (i+k)%512==0 or i+k==deals:
                f.flush()
                print(name,i+k,total,list(stats),round(perf_counter()-start,3),flush=True)
    meta.update(records=total,simulations=stats[0],changes=stats[1],options=stats[2],
                by_finished=list(stats)[3:],sha256=digest(path),seconds=perf_counter()-start)
    (folder/'generated.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('seed',type=int)
    p.add_argument('deals',type=int)
    p.add_argument('--budget',type=int,default=10)
    a=p.parse_args()
    generate(a.name,a.seed,a.deals,a.budget)
