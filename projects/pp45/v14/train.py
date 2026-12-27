"""Resident multi-head training of legal-hand density ratios on frozen traces."""
import os,time,json,subprocess,hashlib
from pathlib import Path
import numpy as np
from .inputs import D,BASE,sha

def main():
    import torch
    torch.manual_seed(140017)
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    dst=D/'learn';dst.mkdir()
    t=time.monotonic()
    x=torch.tensor(np.load(D/'cache/x.npy'),device='cuda')
    m=np.load(D/'cache/m.npy')
    split=m[:,0]<716170001
    train=x[split];val=x[~split];del x
    mean=train.mean((0,1));std=train.std((0,1)).clamp_min(.025)
    tr=(train-mean)/std;va=(val-mean)/std
    stage=torch.tensor(m[~split,1],device='cuda')
    hist=dict(device=torch.cuda.get_device_name(0),seed=140017,train=len(tr),valid=len(va),
              source=sha(BASE/'v14/train.py'),input=sha(BASE/'v13_data/traces.gz'),runs=[])
    def metrics(a):
        loss=-a.log_softmax(1)[:,0]
        return [float(loss.mean()),float(loss[stage<=3].mean()),float(loss[(stage>3)&(stage<=7)].mean()),float(loss[stage>7].mean())]
    for name in ['v11_data/selected/filter.npz','v13_data/fast/best.npz']:
        z=np.load(BASE/name)
        def arr(k):return torch.tensor(z[k],device='cuda').float()
        h=(val[...,:128]-arr('mean'))/arr('std')
        for k in ('0','2','4'):
            h=h@arr(k+'.weight').T+arr(k+'.bias')
            if k!='4':h=h.relu()
        hist[name]=metrics(h.squeeze(-1))
    print(hist,flush=True)
    for j,(w,d,bs,drop) in enumerate([(64,32,512,.06),(128,64,1024,.08),(256,128,1024,.12),(128,64,512,.14)]):
        net=torch.nn.Sequential(torch.nn.Linear(176,w),torch.nn.ReLU(),torch.nn.Linear(w,d),torch.nn.ReLU(),torch.nn.Linear(d,1)).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,fused=True)
        scaler=torch.amp.GradScaler('cuda')
        run=dict(h=[w,d],batch=bs,drop=drop,curve=[],name=f'net{j}.npz')
        hist['runs'].append(run)
        best=100.
        t0=time.monotonic()
        for epoch in range(24):
            if epoch in (13,19):
                opt.param_groups[0]['lr']*=.35
            net.train()
            for i in torch.randperm(len(tr),device='cuda').split(bs):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    h=net[:2](tr[i])
                    h=torch.nn.functional.dropout(h,p=drop)
                    logit=net[2:](h).squeeze(-1).float()
                    loss=-logit.log_softmax(1)[:,0].mean()
                scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            with torch.no_grad():
                net.eval()
                z=torch.cat([net(b).squeeze(-1) for b in va.split(1024)])
                stats=metrics(z)
                run['curve'].append([epoch,*stats,round(time.monotonic()-t0,4)])
                if stats[0]<best:
                    best=stats[0];run.update(best=stats,epoch=epoch)
                    p=dst/run['name']
                    np.savez(p,mean=mean.cpu().numpy(),std=std.cpu().numpy(),**{k:a.cpu().numpy() for k,a in net.state_dict().items()})
                    run['sha']=sha(p)
            (dst/'report.json').write_text(json.dumps(hist,indent=2))
        run['hands_per_second']=len(tr)*32*24/(time.monotonic()-t0)
        print(j,run['best'],run['epoch'],run['hands_per_second'],flush=True)
    hist.update(seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),done=True)
    (dst/'report.json').write_text(json.dumps(hist,indent=2))

if __name__=='__main__':main()
