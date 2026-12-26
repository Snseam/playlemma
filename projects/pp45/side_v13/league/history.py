"""Conditional hand inference at asymmetric endgames. Truth only enters supervised labels."""
import gzip,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from pp45.player import View
from pp45.engine import deal
from gpu.sample_fast import sample_hands
from v13.evidence import evidence,features,digest,read,D,Posterior
from v12 import player,deep,search
OUT=Path(__file__).resolve().parent
NAMES=['deep','K48','V11pure','V12pure','V12strict']
@lru_cache(None)
def fast():
    return Posterior(D/'fast/best.npz',read(D/'fast/report.json')['sha'])
def encode(v,hh):
    return np.column_stack((evidence(v,hh),fast().logits(features(v,hh))))
def interested(v):
    return len(v.hand)>3 and v.opp_n in (2,3) and len(v.actions)>1 and all(m.cards!=v.hand for m in v.actions)
def obs(s,v,seed,style):
    neg=sample_hands(v.hand,v.opp_n,v.history,v.seat,15)
    if len(neg)!=15:return None
    return (seed,style,v.opp_n,encode(v,(s.hands[1-v.seat],)+neg))
@lru_cache(None)
def actor(style):
    return {0:deep.choose,2:search.make(dict(model='V11',mode='pure')),3:player.load('pure'),4:player.load('strict')}[style]
def process(t):
    mode,block=t;out=[]
    for idx in block:
        if mode==-1:
            for g in idx:
                seed=g['seed'];s=deal(seed)
                for i in g['steps']:
                    v=View.from_state(s)
                    if interested(v):
                        out.append(obs(s,v,seed,int(s.turn==g['seat'])))
                    s=s.play(v.actions[i])
                assert s.winner==g['winner'] and s.scores[g['seat']]==g['score']
        else:
            seed=idx;s=deal(seed);op=seed%2
            while s.winner is None and len(s.hands[1-op])>3 and len(s.hands[op])>1:
                v=View.from_state(s)
                if s.turn!=op and interested(v):
                    out.append(obs(s,v,seed,mode))
                i=0 if len(v.actions)==1 else actor(mode if s.turn==op else 3)(v)
                s=s.play(v.actions[i])
    return [x for x in out if x is not None],out.count(None)
def generate(pool,name,jobs):
    path=OUT/(name+'.npz')
    if path.exists():return
    data=[];skip=0;t=time.monotonic()
    for i,(block,n) in enumerate(pool.map(process,jobs)):
        data.extend(block);skip+=n
        if i%64==63:print(name,i+1,len(data),round(time.monotonic()-t,1),flush=True)
    seed,style,k,x=map(np.asarray,zip(*data))
    assert np.isfinite(x).all()
    np.savez_compressed(path,seed=seed,style=style,k=k,x=x,skip=skip)
    print(name,len(data),skip,np.bincount(style),flush=True)
def chunks(mode,items,b=16):
    return [(mode,items[i:i+b]) for i in range(0,len(items),b)]
if __name__=='__main__':
    assert digest(D/'traces.gz')==read(D/'inputs.json')['sha']
    with gzip.open(D/'traces.gz') as f: old=[json.loads(next(f)) for i in range(8192)]
    assert [p[0]['seed'] for p in old]==list(range(716140001,716144097))+list(range(716160001,716164097))
    with ProcessPoolExecutor(2) as pool:
        generate(pool,'old',chunks(-1,old))
        for mode in [2,3,4]:
            start=756000001+(mode-2)*10000
            generate(pool,'train'+str(mode),chunks(mode,range(start,start+4096)))
        for mode in [2,3,4,0]:
            start=757000001+mode*10000
            generate(pool,'dev'+str(mode),chunks(mode,range(start,start+1024),4))
