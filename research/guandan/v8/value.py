"""Train an independent distributional action value model on paired self-play."""
import json
import time
from pathlib import Path

import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F

from .native import BASE, CACHE, digest

def read(path):
    x=np.memmap(path,dtype='<f4',mode='c').reshape(-1,322)
    return th.from_numpy(x)

def features(batch):
    x=batch[:,:320].reshape(-1,160)
    g=batch[:,320:]
    return x,(g+3-(g>0).float()).long(),g+g.sign()

def loss(net,batch):
    x,y,u=features(batch)
    z=net(x).view(-1,2,6)
    util=th.tensor([-4.,-3.,-2.,2.,3.,4.])
    ev=z.softmax(-1)@util
    diff=ev[:,1]-ev[:,0]
    target=u[:,1]-u[:,0]
    mse=((diff-target)**2).mean()
    cross=F.cross_entropy(z.view(-1,6),y.reshape(-1))
    score=(target*(diff>.1)).mean()
    return cross,mse,score

def train(folder,seed=88550101,epochs=15):
    started=time.monotonic()
    th.set_num_threads(1)
    th.manual_seed(seed)
    data=read(folder/'train.f32')
    valid=read(folder/'valid.f32')
    manifest=json.loads((folder/'counter.json').read_text())
    for name in ('valid.f32','train.f32'):
        if manifest[name]['hash']!=digest(folder/name):
            raise ValueError('training input checksum')
    net=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,6))
    opt=th.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    batch=2048
    schedule=th.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
    artifact=folder/'return.bin'
    if artifact.exists():raise FileExistsError(artifact)
    logs=[]
    best=1.e10
    with th.no_grad():
        u=features(valid)[2]
        base=float(((u[:,1]-u[:,0])**2).mean())
    for epoch in range(1,epochs+1):
        for idx in th.randperm(len(data)).split(batch):
            opt.zero_grad(set_to_none=True)
            ce,mse,_=loss(net,data[idx])
            cost=ce+.19*mse
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        schedule.step()
        with th.no_grad():
            values=np.zeros(3)
            for b in valid.split(batch):
                values+=np.array([v.item() for v in loss(net,b)])*len(b)/len(valid)
            ce,mse,score=values.tolist()
            logs.append(dict(epoch=epoch,nll=ce,mse=mse,mean_gain=score))
            if mse<best:
                best=mse
                chosen=epoch
                arrays=[]
                for layer in net:
                    if isinstance(layer,nn.Linear):
                        arrays.extend([layer.weight.T.contiguous().numpy().flatten(),
                                       layer.bias.numpy().copy()])
                weights=np.concatenate(arrays).astype('<f4')
        print(epoch,round(time.monotonic()-started,2),round(ce,4),round(mse,4),
              round(score,4),flush=True)
    weights.tofile(artifact)
    meta=dict(training=digest(Path(__file__)),torch=th.__version__,seed=seed,epochs=epochs,
              baseline_mse=base,selected=chosen,metrics=logs,weights=digest(artifact),
              elapsed=time.monotonic()-started)
    (folder/'return.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    train(CACHE/'a1')
