"""Read packed public trajectory shards and group by sequence and action count."""
import json
from pathlib import Path
import numpy as np
import torch

def shards(path):
    result=sorted(p.parent for p in Path(path).rglob('meta.json') if (p.parent/'sizes.bin').exists())
    if not result:raise ValueError('no complete shards '+str(path))
    return result

def read(path):
    m=json.loads((path/'meta.json').read_text())
    n,t,a=m['groups'],m['events'],m['rows']
    def array(key,shape):
        arr=np.fromfile(path/(key+'.bin'),'<i4' if key=='sizes' else '<f4').reshape(shape)
        if not np.isfinite(arr).all():raise ValueError((path,key))
        return arr
    ns=array('sizes',(n,2))
    if not np.array_equal(ns.sum(0),[t,a]) or not (0<=ns[:,0].min() and ns[:,0].max()<=32 and 2<=ns[:,1].min() and ns[:,1].max()<=50):
        raise ValueError(('sizes',ns.min(0),ns.max(0)))
    q=array('q',(a,2))
    result=array('results',(a,2)) if (path/'results.bin').exists() else None
    if result is not None:assert np.max(np.abs(result[:,1]))<1.00001
    return array('ranks',(n,13,16)),array('hist',(t,64)),array('global',(n,32)),array('actions',(a,128)),ns,q,result

def load(paths):
    total=[];details=[]
    for path in paths:
        ranks,hist,g,acts,ns,q,targets=read(path)
        n=len(ranks);sizes=np.cumsum(ns,0)-ns
        hcap=np.maximum(1,((ns[:,0]+3)//4)*4)
        acap=((ns[:,1]+7)//8)*8
        for k in np.unique(hcap*100+acap):
            idx=np.flatnonzero(hcap*100+acap==k)
            h,w=map(int,divmod(int(k),100))
            ht=np.arange(h)[None,:]<ns[idx,0:1]
            mask=np.arange(w)[None,:]<ns[idx,1:2]
            hi=sizes[idx,0:1]+np.arange(h)[None,:]
            ai=sizes[idx,1:2]+np.arange(w)[None,:]
            def gather(x,ix,mask):
                out=np.zeros((*ix.shape,x.shape[-1]),np.float32)
                out[mask]=x[ix[mask]]
                return out
            seq=gather(hist,hi,ht)
            a=gather(acts,ai,mask)
            score=gather(q,ai,mask)
            if targets is not None:score=np.concatenate([score,gather(targets,ai,mask)],axis=-1)
            xs=[ranks[idx],seq,ns[idx,0].astype('i8'),g[idx],a,mask,score]
            total.append([torch.from_numpy(y).cuda() for y in xs])
        details.append(dict(shard=str(path),groups=n,actions=len(q),events=len(hist)))
    from collections import defaultdict
    by=defaultdict(list)
    for arr in total:by[(arr[1].size(1),arr[4].size(1),arr[6].size(2))].append(arr)
    return [[torch.cat(z,dim=0) for z in zip(*lst)] for lst in by.values()],details

def batch_iter(groups,size,train=True):
    jobs=[]
    for arrays in groups:
        n=len(arrays[0])
        if train:
            order=torch.randperm(n,device='cuda')
            jobs.extend((arrays,b) for b in order.split(size))
        else:
            jobs.extend((arrays,slice(i,i+size)) for i in range(0,n,size))
    if train:
        import random
        random.shuffle(jobs)
    for arrays,idx in jobs:yield tuple(x[idx] for x in arrays)
