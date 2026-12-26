"""Exploratory CUDA league on public observations. The single-call trial stays independent."""
from pathlib import Path
from collections import Counter
from time import monotonic
import json,hashlib,argparse
from gpu.league import Game,save
from compact.nine import finish
from gpu.sample_fast import sample_hands
from .features import encode_many
from .policy import shortlist,config
from challenge.stats import stats,verify
from pp45.player import View
import numpy as np

def pack_batch(views):
    data=encode_many(views)
    n=len(data)
    sizes=[(len(h),len(a)) for _,h,_,a in data]
    x=np.zeros((n,max(1,max(t for t,a in sizes)),64),np.float32)
    actions=np.zeros((n,max(a for t,a in sizes),128),np.float32)
    for i,(_,h,_,a) in enumerate(data):
        x[i,:len(h)]=h;actions[i,:len(a)]=a
    return [np.stack([d[0] for d in data]),x,np.asarray([t for t,a in sizes],dtype='i8'),
            np.stack([d[2] for d in data]),actions]

class Batch:
    def __init__(self,cfg,runner):
        from .train import init
        self.cfg=cfg;self.runner=runner
        path=Path(cfg['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('model changed')
        self.model=init(cfg['model'][0],path).eval()
        self.stats=Counter()

    def choose_many(self,views):
        import torch
        result=[finish(v,True) for v in views]
        ix=[i for i,r in enumerate(result) if r is None]
        if not ix:return result
        cfg=self.cfg
        start=monotonic()
        with torch.inference_mode():
            arrays=[torch.from_numpy(a).cuda() for a in pack_batch([views[i] for i in ix])]
            p=self.model(*arrays)[:,:,0].cpu().numpy()
        self.stats.update(dict(networks=len(ix),network_batches=1,root_s=monotonic()-start))
        jobs=[];meta=[];start=monotonic()
        for j,i in enumerate(ix):
            v=views[i];q=p[j,:len(v.actions)].tolist()
            ids=shortlist(v,q,cfg['top'],cfg.get('diversity',.012),cfg['margin'])
            result[i]=ids[0]
            if len(ids)==1:continue
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,cfg['worlds'])
            if not hh:continue
            jobs.append((v,ids,hh));meta.append((i,q))
            self.stats.update(dict(searches=1,trajectories=len(ids)*len(hh)))
        self.stats['candidates_sample_s']+=monotonic()-start
        start=monotonic()
        if jobs:
            for (v,ids,hh),(i,q),rows in zip(jobs,meta,self.runner.evaluate(jobs),strict=True):
                def key(k):
                    pts,sign=rows[k]
                    return (sum(pts)+sum(sign))/len(hh)+6*q[k],q[k]
                result[i]=max(ids,key=key)
        self.stats['continuation_s']+=monotonic()-start
        return result

def play(left,right,start,n):
    games=[Game(seed,seat) for seed in range(start,start+n) for seat in (0,1)]
    while True:
        queues=[[],[]]
        for g in games:
            while g.state.winner is None and len(g.state.actions())==1:g.play(0)
            if g.state.winner is None:queues[int(g.state.turn!=g.seat)].append(g)
        if not any(queues):break
        for policy,group in zip((left,right),queues):
            if not group:continue
            ans=policy.choose_many([View.from_state(g.state) for g in group])
            for g,i in zip(group,ans,strict=True):g.play(i)
    return [[a.record(),b.record()] for a,b in zip(games[::2],games[1::2],strict=True)]

def main():
    import torch
    from gpu.bulk import Bulk
    from gpu.runfast_batch import BatchedRunFast
    ap=argparse.ArgumentParser()
    ap.add_argument('--deals',type=int,default=1024)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--seed',type=int,default=626001001)
    args=ap.parse_args()
    out=Path('v10_data/cuda-dev');out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    runner=Bulk()
    configs={n:config(n,tag='round3' if n.endswith('pool') else 'round2',worlds=24,margin=.14) for n in ['L-deep','M-pool','L-pool','T-pool']}
    pool={n:Batch(c,runner) for n,c in configs.items()}
    pool['RF']=BatchedRunFast()
    specs=dict(models=configs,seed=args.seed,deals=args.deals,batch=args.batch,device=torch.cuda.get_device_name(),
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='development CUDA FP32, 24x3 cap except RF frozen PP45 transfer, unequal latency')
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=specs:raise ValueError('changed plan')
    save(out/'plan.json',specs)
    for a,b in [('L-deep','RF'),('M-pool','L-deep'),('L-pool','L-deep'),('T-pool','L-deep')]:
        name=a+'-vs-'+b
        if (out/(name+'.json')).exists():continue
        for obj in pool.values():
            if isinstance(obj,Batch):obj.stats.clear()
        pairs=[];start=monotonic()
        for i in range(0,args.deals,args.batch):
            pairs.extend(play(pool[a],pool[b],args.seed+i,min(args.deals-i,args.batch)))
            print(name,len(pairs),round(monotonic()-start,2),flush=True)
        seconds=monotonic()-start
        check=verify(pairs);result=stats(pairs)
        path=out/(name+'.jsonl')
        path.write_text(''.join(json.dumps(p,separators=(',',':'))+'\n' for p in pairs))
        result.update(seconds=seconds,games_per_second=len(pairs)*2/seconds,verified=check,
            records=hashlib.sha256(path.read_bytes()).hexdigest(),actors={n:dict(pool[n].stats) for n in (a,b) if isinstance(pool[n],Batch)})
        save(out/(name+'.json'),result)
    print('CUDA_LEAGUE_OK',flush=True)

if __name__=='__main__':main()
