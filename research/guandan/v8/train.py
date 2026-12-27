"""Reinforce both team policies using paired continuations; no external data."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from .native import BASE, CACHE, PARAMS, library, buffer, duel, digest, source_id

def train(out,seed,steps,batch,lr,temp):
    lib=library()
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(seed=seed,steps=steps,batch=batch,lr=lr,temp=temp,
              source=source_id(),trainer=digest(Path(__file__)),
              bridge=digest(BASE/'native.py'),numpy=np.__version__,
              utc=datetime.now(timezone.utc).isoformat())
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    rng=np.random.default_rng(seed)
    x=rng.normal(0,.065,PARAMS).astype('f')
    x[-64:]=0
    g=np.zeros_like(x)
    first=np.zeros_like(x)
    second=np.zeros_like(x)
    ema=x.copy()
    stats=np.zeros(2)
    total_stats=np.zeros(2)
    last=np.zeros_like(x)
    t0=time.monotonic()
    for i in range(1,steps+1):
        key=int(rng.integers(1,2**63))
        lib.selfplay(buffer(x),key,batch,temp,buffer(g),buffer(stats))
        total_stats+=stats
        first=.90*first+.10*g
        second=.995*second+.005*g*g
        rate=lr*(1-.75*i/steps)
        x+=rate*(first/(1-.9**i))/(np.sqrt(second/(1-.995**i))+1e-6)
        ema+=max(.02,1/i)*(x-ema)
        if i in (20,50,100,200) or i%400==0 or i==steps:
            if not np.isfinite(ema).all(): raise ArithmeticError('divergent policy')
            save=out/f'actor-{i}.bin'
            ema.tofile(save)
            check=duel(ema,last,seed+100000+i,260)
            prior=duel(ema,np.zeros_like(x),seed+300000+i,260)
            log=dict(iteration=i,elapsed=round(time.monotonic()-t0,3),games=2*i*batch,
                     flip=float(total_stats[0]/(i*batch)),mean_abs_diff=float(total_stats[1]/(i*batch)),
                     win_previous=float((check>0).mean()),net_previous=float(check.mean()),
                     win_prior=float((prior>0).mean()),net_prior=float(prior.mean()),
                     norm=float(np.linalg.norm(ema)),weights=digest(save))
            last=ema.copy()
            with (out/'log.jsonl').open('a') as f:
                f.write(json.dumps(log)+'\n')
            print(i,log['elapsed'],round(log['net_previous'],3),round(log['net_prior'],3),
                  round(log['win_prior'],3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('--seed',type=int,default=88100123)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=192)
    p.add_argument('--lr',type=float,default=.009)
    p.add_argument('--temp',type=float,default=.88)
    a=p.parse_args()
    train(CACHE/a.run,a.seed,a.steps,a.batch,a.lr,a.temp)
