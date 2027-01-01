"""Joint response-mask prediction and paired team-value learning on self-play."""
import argparse
import json
from datetime import datetime, timezone
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build import BASE, CACHE, digest, sources
from .data import WIDTH, load

GROUPS=(8,8,8,4)
RETURNS=(-3.,-2.,-1.,1.,2.,3.)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(WIDTH,144)
        self.b=nn.Linear(144,96)
        self.belief=nn.Linear(96,28)
        self.value=nn.Linear(124,64)
        self.end=nn.Linear(64,10)

    def forward(self,x):
        z=F.silu(self.b(F.silu(self.a(x))))
        logits=self.belief(z).split(GROUPS,-1)
        inferred=torch.cat([group.softmax(-1) for group in logits],-1)
        output=self.end(F.silu(self.value(torch.cat([z,inferred],-1))))
        return *logits,output[:,6:],output[:,:6]

def loss(output,y):
    # Joint response masks, next control, first finisher, signed levels.
    target=y[:,-2]
    index=target+3-(target>0).long()
    ce=[F.cross_entropy(z,y[:,j] if j<5 else index) for j,z in enumerate(output)]
    utility=target+target.sign()
    projected=output[-1].softmax(-1)@torch.tensor([-4.,-3.,-2.,2.,3.,4.])
    residual=(projected-utility).view(-1,2)
    pair=(residual[:,1]-residual[:,0]).square().mean()
    return ce[-1]+.26*pair+.30*ce[4]+.38*ce[3]+.15*sum(ce[:3]),ce,pair

def prepare(name):
    x,y,meta=load(name)
    return torch.from_numpy(x),torch.from_numpy(y),meta

def batches(data,shuffle):
    x,y,_=data
    order=torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for idx in order.split(1024):
        yield x[idx].view(-1,WIDTH).float(),y[idx].view(-1,7).long()

@torch.no_grad()
def validation(net,valid):
    net.eval()
    stats=np.zeros(8)
    diffs=np.zeros((5,4))
    for x,y in batches(valid,False):
        out=net(x)
        val,ce,pair=loss(out,y)
        stats+=np.array([v.item() for v in [val,*ce,pair]])*len(x)
        prior=x[:,288]*4
        predicted=out[-1].softmax(-1)@torch.tensor([-4.,-3.,-2.,2.,3.,4.])
        signed=y[:,-2].view(-1,2)
        original=prior.view(-1,2).argmax(-1)
        rows=torch.arange(len(original))
        base=signed[rows,original]
        for j,strength in enumerate((.07,.18,.35,.65,1.1)):
            pick=(predicted+strength*prior).view(-1,2).argmax(-1)
            g=signed[rows,pick]
            diffs[j]+=np.array([(pick!=original).sum(),(g-base).sum(),
                            ((g>0).long()-(base>0).long()).sum(),
                            (g+g.sign()-base-base.sign()).sum()],float)
    return (stats/(2*len(valid[0]))).tolist(),(diffs/len(valid[0])).tolist()

def train(run,partition,seed,epochs):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start=monotonic()
    folder=CACHE/run
    folder.mkdir(exist_ok=False)
    valid=prepare('valid')
    data=prepare(partition)
    assert data[2]['seed']+data[2]['deals']<=valid[2]['seed']
    plan=dict(utc=datetime.now(timezone.utc).isoformat(),seed=seed,epochs=epochs,
              train=data[2],valid=valid[2],torch=torch.__version__,numpy=np.__version__,
              trainer=digest(BASE/'train.py'),loader=digest(BASE/'data.py'),
              encoder=sources('extract'),precision='fp16 cache, fp32 model')
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(run,'prepared',len(data[0]),len(valid[0]),round(monotonic()-start,2),flush=True)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.008)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00022)
    best=None
    for k in range(1,epochs+1):
        net.train()
        for x,y in batches(data,True):
            opt.zero_grad(set_to_none=True)
            value,*_=loss(net(x),y)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        schedule.step()
        metrics,deltas=validation(net,valid)
        if not np.isfinite(metrics).all():raise ValueError('non-finite training')
        record=dict(epoch=k,seconds=monotonic()-start,loss=metrics[0],
                    cross_entropy=metrics[1:7],paired_mse=metrics[-1],paired_deltas=deltas)
        placement=metrics[6]+.26*metrics[-1]+.30*metrics[5]
        record['selection_loss']=placement
        if best is None or placement<best['selection_loss']:
            output=folder/'network.bin'
            arrays=[]
            for layer in net.children():
                arrays.extend([layer.weight.detach().T.contiguous().numpy().ravel(),
                               layer.bias.detach().numpy()])
            np.concatenate(arrays).astype('<f4').tofile(output)
            record['weights']=digest(output)
            best=record
        print(run,k,round(record['seconds'],1),round(placement,5),
              [round(d[3],5) for d in deltas],flush=True)
        with (folder/'log.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    (folder/'selected.json').write_text(json.dumps(best,indent=2)+'\n')
    print(run,'selected',best['epoch'],best['weights'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('run')
    a.add_argument('partition')
    a.add_argument('seed',type=int)
    a.add_argument('--epochs',type=int,default=16)
    args=a.parse_args()
    train(args.run,args.partition,args.seed,args.epochs)
