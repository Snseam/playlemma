"""Group contrastive likelihood ratio from disjoint development games only."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import gzip,json,numpy as np
from pp45.engine import deal
from pp45.player import View
from gpu.sample_fast import sample_hands
from v11.posterior import features, build, SCHEMA_VERSION
from pp45.arena import save
OUT=Path('v11_data/filter2')
def example(row):
    seed,games=json.loads(row);items=[];seen=set()
    for moves in games:
        s=deal(seed)
        for act in moves:
            v=View.from_state(s)
            if (v.history not in seen and len(v.actions)>1 and v.opp_n in range(2,15)
                    and not any(a.cards==v.hand for a in v.actions)):
                seen.add(v.history)
                neg=sample_hands(v.hand,v.opp_n,v.history,v.seat,15)
                if len(neg)==15:
                    x=features(v,(s.hands[1-v.seat],)+neg)
                    items.append(x)
            s=s.play(v.actions[act])
        if s.winner is None:raise ValueError('incomplete')
    return seed,items

def data():
    build()
    f=Path('v11/cache/training.jsonl.gz')
    src=json.loads(Path('v11_data/sources.json').read_text())
    if sha256(f.read_bytes()).hexdigest()!=src['sha256']:raise ValueError('input checksum')
    train=[];valid=[];seen=set()
    with ProcessPoolExecutor(5) as pool, gzip.open(f,'rt') as stream:
        for seed,rows in pool.map(example,stream,chunksize=24):
            if seed in seen or seed>=650000000:raise ValueError('unexpected seed')
            seen.add(seed)
            (train if seed%10 else valid).extend(rows)
            if len(seen)%1500==0:print('deals',len(seen),'groups',len(train),len(valid),flush=True)
    if len(seen)!=src['deals']:raise ValueError('missing')
    return np.asarray(train),np.asarray(valid),src

def main():
    OUT.mkdir(exist_ok=False,parents=True)
    t=perf_counter()
    tr,va,src=data()
    import torch,torch.nn as nn
    torch.manual_seed(119927);torch.set_num_threads(1)
    device='cuda'
    train=torch.from_numpy(tr).to(device);valid=torch.from_numpy(va).to(device)
    mu=train.mean((0,1));std=train.std((0,1)).clamp_min(.035)
    train.sub_(mu).div_(std);valid.sub_(mu).div_(std)
    net=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    scaler=torch.amp.GradScaler('cuda')
    report=dict(seed=119927,groups=len(train),val=len(valid),source=src,feature_version=SCHEMA_VERSION,inputs=128,device=torch.cuda.get_device_name(),schema=sha256(Path('v11/posterior.cpp').read_bytes()).hexdigest(),uniform_nll=float(np.log(16)),curve=[],setup=perf_counter()-t)
    best=99.
    for ep in range(18):
        net.train()
        opt.param_groups[0]['lr']=.002*(.14+.86*(1-ep/18))
        for idx in torch.randperm(len(train),device=device).split(1024):
            x=train[idx];opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p=net(x).squeeze(-1)
            loss=-torch.log_softmax(p.float(),dim=1)[:,0].mean()
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        net.eval()
        with torch.no_grad():
            p=net(valid).squeeze(-1);lp=torch.log_softmax(p,dim=1)
            nll=-lp[:,0].mean().item();probs=lp.exp()
            r=dict(epoch=ep+1,nll=nll,accuracy=float(((p[:,1:]<p[:,:1]).all(1).float()).mean()),ess=float((1/(probs**2).sum(1)).mean()),seconds=perf_counter()-t)
            report['curve'].append(r)
            print(r,flush=True)
            if nll<best:
                best=nll
                params={k:v.cpu().numpy() for k,v in net.state_dict().items()}
                np.savez(OUT/'policy.npz',mean=mu.cpu().numpy(),std=std.cpu().numpy(),**params)
                np.savez(OUT/'fixture.npz',x=va[:4],p=p[:4].cpu().numpy())
                report['selected']=dict(**r,sha256=sha256((OUT/'policy.npz').read_bytes()).hexdigest())
            report['peak_bytes']=torch.cuda.max_memory_allocated()
            save(OUT/'report.json',report)
    print('FILTER_OK',flush=True)
if __name__=='__main__':main()
