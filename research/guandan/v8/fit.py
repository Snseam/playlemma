"""Conditional logistic fit on simultaneous, physically consistent hands."""
import argparse
import ctypes as c
import json
import time
from pathlib import Path

import numpy as np
from .native import BASE, CACHE, buffer, model, digest
from .inference import build, ptr, integer

def features(weights,seed,deals,alternatives=8):
    lib=build('posterior.cpp')
    lib.generate.argtypes=[ptr,c.c_uint64,integer,integer,ptr]
    raw=np.empty((deals*12,alternatives,48),'f')
    count=lib.generate(buffer(weights),seed,deals,alternatives,buffer(raw))
    return raw[:count]

def objective(w,x):
    logit=x@w
    logit-=logit.max(axis=1,keepdims=True)
    p=np.exp(logit)
    p/=p.sum(axis=1,keepdims=True)
    loss=-np.log(np.maximum(1.e-30,p[:,0])).mean()
    correct=((p[:,0]==p.max(1))/(p==p.max(1,keepdims=True)).sum(1)).mean()
    return p,float(loss),float(correct)

def fit(directory,checkpoint,seed,deals):
    started=time.monotonic()
    weights=directory/f'actor-{checkpoint}.bin'
    actor=model(weights)
    output=directory/'belief.bin'
    if output.exists():raise FileExistsError(output)
    train=features(actor,seed,deals)
    valid=features(actor,seed+1,deals//8)
    print('groups',train.shape,valid.shape,'seconds',time.monotonic()-started,flush=True)
    rng=np.random.default_rng(seed)
    w=np.zeros(48,'f')
    v=np.zeros_like(w)
    s=np.zeros_like(w)
    step=0
    for epoch in range(14):
        perm=rng.permutation(len(train))
        for start in range(0,len(train),512):
            x=train[perm[start:start+512]]
            p,*_=objective(w,x)
            p[:,0]-=1
            grad=np.einsum('ij,ijk->k',p,x)/len(x)+w*.0006
            step+=1
            v=.9*v+.1*grad
            s=.99*s+.01*grad**2
            w-=.014*(1-.8*epoch/14)*(v/(1-.9**step))/(np.sqrt(s/(1-.99**step))+1e-6)
    _,loss,acc=objective(w,valid)
    assert np.isfinite(w).all()
    w.tofile(output)
    meta=dict(algorithm='joint ranker, 1 true + 7 shuffled allocations',actor=digest(weights),
              checkpoint=checkpoint,seed=seed,validation_seed=seed+1,deals=deals,train=len(train),
              validation_deals=deals//8,validation=len(valid),validation_nll=loss,validation_acc=acc,
              elapsed=time.monotonic()-started,belief=digest(output),
              sources={k:digest(BASE/k) for k in ['belief.hpp','posterior.cpp','fit.py','inference.py']})
    (directory/'belief.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory')
    p.add_argument('--checkpoint',type=int,default=2000)
    p.add_argument('--seed',type=int,default=88150001)
    p.add_argument('--deals',type=int,default=10400)
    a=p.parse_args()
    fit(CACHE/a.directory,a.checkpoint,a.seed,a.deals)
