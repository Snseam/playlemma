"""Fit a feed-forward policy from independent self-play training partitions."""
import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as fn

from .build import BASE, CACHE, PARENT, PTR, INT, digest, library, sources

FEATURES = 288
WIDTHS = (FEATURES,160,96,48,3)
# Utility residual, V8 actor bonus, V8 return bonus, imitation, win head.
# Index 0 is the unchanged no-rollout order, used as the training reference.
CONFIGS = ((0,.1,1,0,0), (1,.015,1.39,0,0), (1,.035,1.35,0,0),
           (1,.055,1.45,0,0), (1,.025,1.25,.20,0), (1,.025,1.25,0,.7),
           (0,0,0,1,0), (1,.01,1.05,.08,.6))

class Dataset:
    def __init__(self,parts):
        lib=library('extract')
        lib.extract.argtypes=[PTR,PTR,PTR,INT,INT,PTR,PTR,PTR]
        parents=[PARENT/k for k in ('actor-2000.bin','return.bin')]
        weights=[p.read_bytes() for p in parents]
        self.meta={}
        self.n=self.k=0
        for label in parts:
            folder=CACHE/label
            meta=json.loads((folder/'generated.json').read_text())
            if (meta['width']!=lib.width() or meta['sha256']!=digest(folder/'rows.bin')
                or any(meta['weights'][p.name]!=digest(p) for p in parents)
                or meta['source']!=sources('teacher')):
                raise ValueError('sample or teacher mismatch')
            self.n+=meta['records']
            self.k+=meta['options']
            self.meta[label]=meta
        x=np.empty((self.k,FEATURES),'f')
        y=np.empty((self.k,6),'f')
        sizes=np.empty(self.n,'i')
        i=j=0
        for label,manifest in self.meta.items():
            raw=np.memmap(CACHE/label/'rows.bin',mode='r',dtype='u1')
            if len(raw)!=lib.width()*manifest['records']:
                raise ValueError('incomplete training sample')
            n=manifest['records']
            k=lib.extract(*weights,raw.ctypes.data,n,self.k-j,x[j:].ctypes.data,
                          y[j:].ctypes.data,sizes[i:].ctypes.data)
            if k!=manifest['options']:
                raise ValueError(('extract',k,manifest['options']))
            j+=k;i+=n
        assert np.isfinite(y).all() and np.isfinite(x).all()
        mask=np.arange(8)<sizes[:,None]
        starts=np.cumsum(sizes)-sizes
        self.rows=th.from_numpy(np.where(mask,starts[:,None]+np.arange(8),-1))
        self.x=th.from_numpy(x)
        self.y=th.from_numpy(y)

    def batch(self,idx):
        table=self.rows[idx]
        mask=table>=0
        ix=table[mask]
        return self.x[ix], self.y[ix], mask

def pack(x,mask):
    buf=x.new_zeros((*mask.shape,x.shape[-1]))
    buf[mask]=x
    return buf

def training_loss(output,target,mask):
    # Each observation has 2..8 alternatives evaluated on the same hidden worlds.
    # Residual errors are centered within the observation before comparison.
    net,win,teacher,q,actor,trials=target.unbind(-1)
    delta,imitation,head=output.unbind(-1)
    err=(q+delta)-(net+2*win-1)
    e,logits,chosen=pack(th.stack([err,imitation+.12*(actor+10*q),teacher],-1),mask).unbind(-1)
    count=mask.sum(-1)
    centered=((e.square().sum(-1)-e.sum(-1).square()/count)/(count-1)).mean()
    cross=-(fn.log_softmax(logits.masked_fill(~mask,-1e6),-1)*chosen).sum(-1).mean()
    chance=fn.binary_cross_entropy_with_logits(head,win)
    return centered+.24*err.square().mean()+.28*cross+.48*chance

def decisions(out,y):
    return th.stack([out[:,0],y[:,4],y[:,3],out[:,1]+.12*(y[:,4]+10*y[:,3]),
                     2*th.sigmoid(out[:,2])-1],dim=1)

@th.no_grad()
def validate(model,valid):
    model.eval()
    config=th.tensor(CONFIGS,dtype=th.float32)
    totals=np.zeros((len(CONFIGS),4))
    total_loss=0
    for i in range(0,valid.n,2048):
        x,y,mask=valid.batch(slice(i,i+2048))
        out=model(x)
        total_loss+=float(training_loss(out,y,mask))*len(mask)
        pred=pack(decisions(out,y)@config.T,mask)
        choice=pred.masked_fill(~mask[...,None],-1e6).argmax(1)
        labels=pack(y[:,:3],mask)
        actual=labels[th.arange(len(mask))[:,None],choice]
        relative=actual[:,:,:2]-labels[:,0:1,:2]
        totals[:,:2]+=relative.sum(0).numpy()
        totals[:,2]+=actual[:,:,2].sum(0).numpy()
        totals[:,3]+=(choice>0).sum(0).numpy()
    stats=[dict(net=a,win=b,agreement=c,change=d,utility=a+2*b)
           for a,b,c,d in (totals/valid.n).tolist()]
    return total_loss/valid.n,stats

def train(name,parts,seed,epochs,validset):
    start=perf_counter()
    th.set_num_threads(1)
    th.manual_seed(seed)
    folder=CACHE/name
    folder.mkdir(exist_ok=False)
    valid=Dataset([validset])
    train=Dataset(parts)
    for t in train.meta.values():
        v=valid.meta[validset]
        assert t['seed']+t['deals']<=v['seed'] or v['seed']+v['deals']<=t['seed']
    print('loaded',train.n,train.k,valid.n,valid.k,round(perf_counter()-start,2),flush=True)
    plan=dict(utc=datetime.now(timezone.utc).isoformat(),train=train.meta,valid=valid.meta,
              seed=seed,epochs=epochs,layer_sizes=WIDTHS,configurations=CONFIGS,
              extract=sources('extract'),trainer=digest(Path(__file__)),
              numpy=np.__version__,torch=th.__version__)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    layers=[]
    for a,b in zip(WIDTHS,WIDTHS[1:]):
        layers.extend([nn.Linear(a,b),nn.SiLU()])
    model=nn.Sequential(*layers[:-1])
    optimizer=th.optim.AdamW(model.parameters(),lr=.003,weight_decay=.008)
    schedule=th.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00022)
    best=float('inf')
    for epoch in range(1,epochs+1):
        model.train()
        for idx in th.randperm(train.n).split(768):
            xb,yb,mask=train.batch(idx)
            loss=training_loss(model(xb),yb,mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
        schedule.step()
        metric,stats=validate(model,valid)
        if not np.isfinite(metric):
            raise ArithmeticError('divergent model')
        arrays=[]
        for linear in model:
            if isinstance(linear,nn.Linear):
                arrays.extend([linear.weight.detach().T.contiguous().numpy().ravel(),
                               linear.bias.detach().numpy()])
        artifact=folder/f'net-{epoch}.bin'
        np.concatenate(arrays).astype('<f4').tofile(artifact)
        record=dict(epoch=epoch,validation_loss=metric,validation=stats,
                    weights=digest(artifact),seconds=perf_counter()-start)
        with (folder/'log.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(name,epoch,round(record['seconds'],1),round(metric,5),
              [round(v['utility'],4) for v in stats],flush=True)
        if metric<best:
            best=metric
            selected=record
    (folder/'selected.json').write_text(json.dumps(selected,indent=2)+'\n')
    print('selected',selected['epoch'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--parts',nargs='+',default=['train-a','train-b'])
    p.add_argument('--valid',default='valid')
    p.add_argument('--seed',type=int,default=91220001)
    p.add_argument('--epochs',type=int,default=20)
    a=p.parse_args()
    train(a.name,a.parts,a.seed,a.epochs,a.valid)
