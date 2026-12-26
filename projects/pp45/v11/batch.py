"""T4 throughput and inference audit on separate development deals, not the official match."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json,subprocess
from gpu.bulk import Bulk
from gpu.sample_fast import sample_hands
from gpu.league import Game,save
from compact.nine import finish
from challenge.stats import verify
from pp45.player import View
from . import ending
from .filter import Posterior
import numpy as np

class Batch:
    def __init__(self,cfg):
        self.cfg=cfg;self.runner=Bulk(chunk_size=8192)
        self.posterior=Posterior(Path(cfg['filter']),cfg['filter_sha'])
        self.totals=dict(views=0,rollouts=0,hypotheses=0,exact=0,filter_groups=0)
    def choose(self,views):
        t=self.totals;t['views']+=len(views)
        c=self.cfg;results=[];active=[]
        for i,(v,ours) in enumerate(views):
            f=finish(v,True)
            if f is None and ours and v.opp_n==1:
                f=ending.choose(v,c['late_bonus']);t['exact']+=int(f is not None)
            results.append(f)
            if f is None:active.append(i)
        if not active:return results
        logits=self.runner.roots([views[i][0] for i in active])
        jobs=[];info=[];packed=[]
        from .posterior import features
        for i,q in zip(active,logits,strict=True):
            v,ours=views[i]
            p=c['end'] if ours and v.opp_n<=c['end_threshold'] else c['opening']
            ids=sorted(range(len(q)),key=lambda j:-q[j])[:p['top']]
            ids=[k for k in ids if q[k]>=q[ids[0]]-c['cut']]
            results[i]=ids[0]
            if len(ids)<2:continue
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,p['worlds'])
            if not hh:continue
            score=p['power'] and v.opp_n>1
            if score:packed.append(features(v,hh))
            info.append((i,p,q,score));jobs.append((v,ids,hh))
            t['rollouts']+=len(hh)*len(ids);t['hypotheses']+=len(hh)
        if packed:
            logits=self.posterior.logits(np.concatenate(packed));idx=0
        for (i,p,q,score),(_,ids,hh),rows in zip(info,jobs,self.runner.evaluate(jobs),strict=True):
            n=len(hh);weights=None
            if score:
                y=logits[idx:idx+n];idx+=n;t['filter_groups']+=1
                u=np.exp(p['power']*(y-y.max()));w=c['mix']
                weights=((1-w)*u/u.mean()+w).tolist()
            def key(act):
                a,b=rows[act]
                s=sum(a)+p['bonus']*sum(b) if weights is None else sum(z*(x+p['bonus']*y) for x,y,z in zip(a,b,weights))
                return (s/n+p['prior']*q[act],q[act])
            results[i]=max(ids,key=key)
        return results

def main():
    out=Path('v11_data/cuda');out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('v11_data/selected/player.json').read_text())
    assert cfg['late']==1 and cfg['opening']==cfg['renew']==cfg['follow']==dict(top=3,worlds=34,power=0,bonus=1,prior=6)
    b=Batch(cfg);ending.build()
    from .posterior import build
    build()
    start=664001001;n=2048;batch=256
    save(out/'plan.json',dict(start=start,deals=n,batch=batch,cfg=cfg,code=sha256(Path(__file__).read_bytes()).hexdigest(),description='Frozen V11 and V9 both using shared CUDA roots and rollouts. Throughput and CPU parity only.'))
    with (out/'telemetry.csv').open('w') as log:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','500'],stdout=log)
        try:
            begin=perf_counter();pairs=[]
            with (out/'games.jsonl').open('w') as stream:
                for off in range(0,n,batch):
                    games=[Game(seed,seat) for seed in range(start+off,start+off+batch) for seat in (0,1)]
                    while True:
                        q=[]
                        for g in games:
                            while g.state.winner is None and len(g.state.actions())==1:g.play(0)
                            if g.state.winner is None:q.append(g)
                        if not q:break
                        r=b.choose([(View.from_state(g.state),g.state.turn==g.seat) for g in q])
                        for g,i in zip(q,r,strict=True):g.play(i)
                    for a,d in zip(games[::2],games[1::2],strict=True):
                        pair=[a.record(),d.record()];pairs.append(pair)
                        stream.write(json.dumps(pair,separators=(',',':'))+'\n')
                    stream.flush();print(len(pairs),round(perf_counter()-begin,2),flush=True)
            elapsed=perf_counter()-begin
        finally:monitor.terminate();monitor.wait()
    save(out/'report.json',dict(elapsed=elapsed,games_per_second=2*n/elapsed,audit=verify(pairs),totals=b.totals,sha256=sha256((out/'games.jsonl').read_bytes()).hexdigest()))
    print('BATCH_OK',flush=True)
if __name__=='__main__':main()
