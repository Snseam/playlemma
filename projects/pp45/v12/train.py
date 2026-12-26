"""League Monte Carlo improvement, matched-world distillation, clipped on-policy update."""
from pathlib import Path
from random import Random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json,time,multiprocessing,subprocess
import numpy as np
from compact.policy import Player
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from gpu.bulk import Bulk
from gpu.sample_fast import sample_hands
from v11.filter import Posterior
from challenge.refine import restore
from gpu.distill import model_from_parameters,export
from functools import lru_cache
D=Path('v12_data/league')
BASE='compact_data/v8-6.bin'
HIST=['challenge_data/v6-4.bin','challenge_data/student-8.bin',BASE]
def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
@lru_cache(None)
def net(p):return Player(Path(p))
@lru_cache(None)
def posterior():
    a=json.loads(Path('v11_data/selected/player.json').read_text())
    return Posterior(Path(a['filter']),a['filter_sha'])
def simulate(seed,cur,league):
    rng=Random(seed+8927);other=rng.choice(league);seat=seed%2
    s=deal(seed);steps=[];samples=[];out=[]
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:i=0
        else:
            q,_,buf=net(cur if v.seat==seat else other).infer(v,(),0,True)
            order=sorted(range(len(q)),key=lambda k:-q[k]);i=order[0]
            if any(a.cards==v.hand for a in v.actions):i=next(j for j,a in enumerate(v.actions) if a.cards==v.hand)
            elif v.seat==seat or other==cur:
                ids=order[:7]
                if len(order)>7:ids.append(rng.choice(order[7:]))
                i=rng.choices(ids,[np.exp((q[k]-q[i])/.055) for k in ids])[0]
                x=np.frombuffer(bytes(buf),dtype='<f4').reshape(-1,384)[ids]
                samples.append((v,ids,x,ids.index(i),[q[k] for k in ids]))
        steps.append(i);s=s.play(v.actions[i])
    for v,ids,x,chosen,q in samples:
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,48)
        if not hh:continue
        w=posterior().weights(v,hh,.72,.20) if v.history and 1<v.opp_n<15 else None
        reward=s.scores[v.seat]+(3 if v.seat==s.winner else -3)
        out.append((v,ids,hh,x,chosen,q,w,reward))
    return (seed,seat,other,steps,s.winner,s.scores[seat]),out
@lru_cache(None)
def runner():return Bulk(chunk_size=8192)
def generate(job):
    start,n,cur,league=job
    rows=[];records=[]
    for seed in range(start,start+n):
        rec,group=simulate(seed,cur,league);rows+=group;records.append(rec)
    results=runner().evaluate([(v,ids,h) for v,ids,h,*_ in rows])
    arr=np.zeros((len(rows),8,391),np.float32);rollouts=0
    for j,((v,ids,h,x,idx,q,w,reward),r) in enumerate(zip(rows,results,strict=True)):
        y=arr[j,:len(ids)];y[:,7:]=x;y[:,0]=1;y[:,1]=q;y[idx,4]=1;y[:,5]=reward;y[:,6]=len(v.history)
        rewards=np.array([r[i] for i in ids],dtype='f')
        y[:,2:4]=rewards.mean(2) if w is None else rewards@np.asarray(w,dtype='f')/len(h)
        rollouts+=len(h)*len(ids)
    return records,arr,rollouts

def fit(directory,cur,training,validation,seed):
    import torch
    torch.manual_seed(seed);torch.set_num_threads(1)
    model=model_from_parameters(restore(Path(cur)),'cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.000055,fused=True)
    scaler=torch.amp.GradScaler('cuda')
    def prep(a):
        data=torch.from_numpy(a).to('cuda')
        return data,data[:,:,0].bool(),(data[:,:,2]+3*data[:,:,3])/21
    data,mask,target=prep(training);val,m,t=prep(validation)
    def assess():
        with torch.no_grad():
            y=model(val[:,:,7:]).squeeze(-1).masked_fill(~m,-1e4)
            value=t.gather(1,y.argmax(1,keepdim=True))[:,0]
            return float(((t.masked_fill(~m,-1e4).amax(1)-value)*21).mean())
    init=assess();best=init;curve=[];choice=cur
    for epoch in range(1,7):
        parts=[]
        for idx in torch.randperm(len(data),device='cuda').split(512):
            a=data[idx];valid=mask[idx];z=target[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):pred=model(a[:,:,7:]).squeeze(-1)
            pred=pred.float()
            lp=torch.log_softmax((pred/.055).masked_fill(~valid,-1e4),1)
            old=torch.log_softmax((a[:,:,1]/.055).masked_fill(~valid,-1e4),1)
            ratio=((lp-old)*a[:,:,4]).sum(1).exp()
            adv=((a[:,0,5]/21-(old.exp()*z).sum(1))/.5).clamp(-2,2)
            pg=-torch.minimum(adv*ratio,adv*ratio.clamp(.85,1.15)).mean()
            kl=(old.exp()*(old-lp)).sum(1).mean()
            delta=(pred-z)*valid
            err=(delta-delta.sum(1,keepdim=True)/valid.sum(1,keepdim=True))*valid
            centered=(err.square().sum(1)/valid.sum(1)).mean()
            teacher=torch.softmax((z/.055).masked_fill(~valid,-1e4),1)
            distill=-(teacher*lp).sum(1).mean()
            loss=distill+.12*pg+.7*kl+9*centered+.6*((pred-a[:,:,1]).square()*valid).mean()
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            parts.append(torch.stack([distill,pg,kl,centered,loss]).detach())
        metrics=torch.stack(parts).mean(0).tolist();regret=assess()
        file=directory/('e%d.bin'%epoch);sig=export(model,file)
        curve.append(dict(epoch=epoch,regret=regret,metrics=metrics,sha256=sig))
        if regret<best:best=regret;choice=str(file)
    return dict(initial=init,best=best,choice=choice,curve=curve,metrics=['distill','clipped_pg','kl','centered','total'],peak_bytes=torch.cuda.max_memory_allocated())

def main():
    D.mkdir(exist_ok=False,parents=True)
    cur=BASE;prior=[];begin=time.monotonic()
    save(D/'plan.json',dict(start=701000001,rounds=4,deals=4096,valid=512,worlds=48,base=digest(cur),source=digest(__file__)))
    mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','1000'],stdout=(D/'telemetry.csv').open('w'))
    try:
        with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
            for r in range(4):
                d=D/f'r{r}';d.mkdir()
                start=701000001+r*10000
                league=[cur]*5+HIST+prior[-3:]
                groups=[];records=[];rollouts=0
                for rec,arr,n in pool.map(generate,[(start+i,64,cur,league) for i in range(0,4096,64)]):
                    groups.append(arr);records+=rec;rollouts+=n
                    if len(groups)%16==0:print(r,len(records),rollouts,round(time.monotonic()-begin,2),flush=True)
                train=np.concatenate(groups[:-8]);valid=np.concatenate(groups[-8:])
                del groups
                with (d/'records.jsonl').open('w') as f:
                    for a in records:f.write(json.dumps(a,separators=(',',':'))+'\n')
                fitlog=fit(d,cur,train,valid,118052+r)
                save(d/'report.json',dict(start=start,actor=cur,league=league,opponents=dict(Counter(x[2] for x in records)),games=len(records),train=len(train),valid=len(valid),rollouts=rollouts,seconds=time.monotonic()-begin,**fitlog))
                prior.append(str(d/'e1.bin'));cur=fitlog['choice']
                print('ROUND',r,fitlog['initial'],fitlog['best'],cur,flush=True)
                del train,valid
    finally:mon.terminate();mon.wait()
    print('LEAGUE_OK',flush=True)
if __name__=='__main__':main()
