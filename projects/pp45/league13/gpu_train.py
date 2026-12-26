"""Batched sequence-form CFR+ against self and a fixed historical league, then policy distillation."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import subprocess,json,numpy as np,torch
from torch import nn
D=Path('league13_data')
def sha(p):return sha256(p.read_bytes()).hexdigest()
def tensor(x):return torch.as_tensor(x,device='cuda')
def parts(z,p):
    # Insert one unused sequence for padded moves, keeping all legal ids disjoint.
    offset=1;features=[];rows=[];depth=[];indices=[];heads=[];hist=[]
    for g in z:
        r=g['a'+str(p)].astype('i8')
        rows.append(np.where(r<0,0,r+offset));depth.append(g['d'+str(p)])
        features.append(g['x'+str(p)])
        indices.append(g['idx'][p].astype('i8')+offset);heads.append(offset)
        y=g['league'+str(p)]
        hist.append(y.mean(0));offset+=y.shape[1]
    r=tensor(np.concatenate(rows));d=tensor(np.concatenate(depth))
    return dict(n=offset,x=tensor(np.concatenate(features)).float(),root=tensor(heads),
                ids=r[:,1:],par=r[:,0],idx=tensor(np.concatenate(indices)),
                layers=[torch.where(d==i)[0] for i in (1,2)],
                hist=tensor(np.concatenate([[0],*hist])).float())
def realize(b,prob):
    x=torch.zeros_like(b['hist']);x[b['root']]=1
    for i in b['layers']:
        x[b['ids'][i]]=x[b['par'][i],None]*prob[i]
    x[0]=0
    return x
def back(b,u,prob=None,reg=None):
    for i in reversed(b['layers']):
        ids=b['ids'][i];q=u[ids].masked_fill(ids==0,-1e10)
        if reg is None:val=q.max(1).values
        else:
            val=(q*prob[i]).sum(1)
            reg[i]=(reg[i]+q-val[:,None]).clamp_min(0)
        u.index_add_(0,b['par'][i],val)
    return u[b['root']]
def policy(b,r):
    s=r.sum(1,keepdim=True)
    a=torch.where(s>0,r,(b['ids']>0).float())
    return a/a.sum(1,keepdim=True)
def grad(b,c,other,pay,p):
    val=pay*other[c['idx']]
    return torch.zeros_like(b['hist']).index_add_(0,b['idx'],val if p==0 else -val)
def audit(b,x,pay):
    vals=[];avg=[]
    for p in (0,1):
        a=b[p];c=b[1-p]
        vals.append(back(a,grad(a,c,x[1-p],pay,p)))
        u=grad(a,c,c['hist'],pay,p)
        per=torch.zeros_like(u)
        # Historical expected value over the full batch per side.
        avg.append((x[p]*u).sum()/a['root'].numel())
    return torch.stack([(vals[0]+vals[1]).mean()/2,(avg[0]+avg[1])/2]).tolist()
def cfr(b,pay,mix,rounds):
    reg=[torch.zeros_like(a['ids'],dtype=torch.float32) for a in b]
    prob=[policy(a,r) for a,r in zip(b,reg)]
    x=[realize(a,y) for a,y in zip(b,prob)]
    avg=[torch.zeros_like(y) for y in x];curve={}
    for t in range(1,rounds+1):
        for p in (0,1):
            a=b[p];c=b[1-p]
            opponent=(1-mix)*x[1-p]+mix*c['hist']
            back(a,grad(a,c,opponent,pay,p),prob[p],reg[p])
            prob[p]=policy(a,reg[p]);x[p]=realize(a,prob[p])
            avg[p].add_(x[p],alpha=t)
        if t in (1,8,32,rounds):
            mean=[v*(2/(t*(t+1))) for v in avg]
            curve[t]=audit(b,mean,pay)
    targets=[];weight=[]
    for a,v in zip(b,mean):
        z=v[a['ids']];s=z.sum(1,keepdim=True)
        targets.append(z/s.clamp_min(1.e-12));weight.append(s.squeeze(1).sqrt())
    return torch.cat(targets),torch.cat(weight),curve

def main():
    t=monotonic();torch.manual_seed(130881);torch.set_num_threads(1)
    paths=sorted(Path('pack').glob('*.npz'));assert len(paths)==144
    z=[dict(np.load(p,allow_pickle=False)) for p in paths]
    report=dict(gpu=torch.cuda.get_device_name(),source=sha(Path(__file__)),inputs={p.name:sha(p) for p in paths},runs={})
    b=[parts(z,p) for p in (0,1)]
    x=torch.cat([a['x'] for a in b])
    mask=torch.cat([a['ids']==0 for a in b]);n=len(x)
    split=tensor(np.concatenate([np.repeat(np.arange(len(z)),[len(g['a'+str(p)]) for g in z]) for p in (0,1)]))
    pay=tensor(np.concatenate([g['pay']/g['mass'] for g in z],axis=1)).float()
    report.update(infos=n,leaves=pay.shape[1],load=monotonic()-t)
    print('loaded',n,pay.shape,flush=True)
    for tag,mix,bonus in [('safe',0.,0.),('pool',.20,.10),('guard',.06,.03)]:
        start=monotonic()
        y,w,curve=cfr(b,pay[0]+bonus*pay[1],mix,256)
        torch.cuda.synchronize();cfr_s=monotonic()-start
        train=torch.where((split<120)&(w>0))[0];valid=torch.where((split>=120)&(w>0))[0]
        r=dict(mix=mix,bonus=bonus,cfr_s=cfr_s,curve=curve,train=len(train),valid=len(valid),epochs=[])
        print(tag,r,flush=True)
        net=nn.Sequential(nn.Linear(128,192),nn.ReLU(),nn.Linear(192,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
        scaler=torch.amp.GradScaler('cuda')
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.0001)
        best=1e9
        for epoch in range(1,61):
            for idx in train[torch.randperm(len(train),device='cuda')].split(4096):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=net(x[idx]).squeeze(-1).float().masked_fill(mask[idx],-1e8)
                    loss=-(torch.log_softmax(logits,1)*y[idx]).sum(1)
                    loss=(loss*w[idx]).mean()
                scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            sched.step()
            if epoch==1 or epoch%3==0:
                with torch.no_grad():
                    pred=torch.cat([net(x[i]).squeeze(-1) for i in valid.split(8192)]).masked_fill(mask[valid],-1e8)
                    ce=float((-(pred.log_softmax(1)*y[valid]).sum(1)*w[valid]).sum()/w[valid].sum())
                    r['epochs'].append([epoch,ce,float((pred.argmax(1)==y[valid].argmax(1)).float().mean())])
                    if ce<best:
                        best=ce;file=D/(tag+'.npz')
                        np.savez(file,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
                        r.update(sha=sha(file),best_epoch=epoch,ce=ce)
        r['seconds']=monotonic()-start;report['runs'][tag]=r
        print(tag,r['seconds'],r['best_epoch'],r['ce'],flush=True)
        report.update(seconds=monotonic()-t,peak=torch.cuda.max_memory_allocated())
        (D/'gpu.json').write_text(json.dumps(report,indent=2))
    print('FINISHED',flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    m=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','300'],stdout=(D/'gpu.csv').open('w'))
    try:main()
    finally:m.terminate();m.wait()
