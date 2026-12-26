"""Offline counterfactual relabelling. Frozen deep development traces only."""
from .evidence import D,ROOT,digest,read,write
from gpu.bulk import Bulk
from gpu.sample_fast import sample_hands
from v11.posterior import features
from v11.filter import Posterior
from pp45.engine import deal
from pp45.player import View
from compact.nine import finish
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from time import monotonic
import gzip,json,numpy as np,subprocess,multiprocessing as mp
OUT=D/'label'
@lru_cache(None)
def runner(chunk):
    return Bulk(weights=ROOT/'v12_data/roller/e11.bin',root=ROOT/'v12_data/imit/e7.bin',chunk_size=chunk)
def batch(j):
    games,chunk,worlds=j
    start=monotonic();r=runner(chunk)
    data=[]
    for pair in games:
        for g in pair:
            s=deal(g['seed'])
            for i in g['steps']:
                v=View.from_state(s)
                if v.seat!=g['seat'] and len(v.actions)>1 and v.opp_n>=2 and finish(v,True) is None:
                    data.append((g['seed'],v,s.hands[g['seat']]))
                s=s.play(v.actions[i])
            assert s.winner==g['winner'] and s.scores[g['seat']]==g['score']
    q=r.roots([v for _,v,h in data]);jobs=[];meta=[]
    for (seed,v,truth),y in zip(data,q,strict=True):
        ids=sorted(range(len(y)),key=lambda i:-y[i])[:6]
        h=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if len(h)!=worlds:continue
        jobs.append((v,ids,h+(truth,)))
        meta.append([seed,len(v.hand),v.opp_n,int(v.target is None),len(v.history),len(ids),*ids,*[y[i] for i in ids]])
    mid=monotonic()
    values=r.evaluate(jobs)
    out=np.zeros((len(jobs),6,worlds+1,2),dtype='i1')
    qmat=np.zeros((len(jobs),18),'f8')
    for i,((_,ids,_),d,row) in enumerate(zip(jobs,values,meta,strict=True)):
        qmat[i,:len(row)]=row
        out[i,:len(ids)]=np.array([d[k] for k in ids]).transpose(0,2,1)
    return qmat,out,np.array([mid-start,monotonic()-mid]),sum(len(ids)*len(h) for v,ids,h in jobs)
def execute(pool,game,chunk,bsize,w):
    start=monotonic()
    rows=list(pool.map(batch,[(game[i:i+bsize],chunk,w) for i in range(0,len(game),bsize)]))
    q=np.concatenate([r[0] for r in rows]);z=np.concatenate([r[1] for r in rows]);n=sum(r[-1] for r in rows)
    seconds=monotonic()-start
    return q,z,dict(groups=len(q),rollouts=n,seconds=seconds,games_per_s=2*len(game)/seconds,rollouts_per_s=n/seconds,worker_seconds=np.sum([r[2] for r in rows],0).tolist(),hash=sha256(q.tobytes()+z.tobytes()).hexdigest())
def main():
    OUT.mkdir(exist_ok=False)
    t=monotonic();traces=[json.loads(r) for r in gzip.open(D/'traces.gz')]
    cfg=read(ROOT/'v12_data/paired-k48/protocol.json')['spec']['matches'][0]['first']
    assert digest(ROOT/cfg['root'])==cfg['sha256'] and digest(ROOT/cfg['roller'])==cfg['roller_sha']
    log=(OUT/'samples.csv').open('w')
    mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','500'],stdout=log)
    report=dict(root=cfg['sha256'],roller=cfg['roller_sha'],source=digest(ROOT/"v13/label.py"),input=digest(D/'traces.gz'),bench=[],batches=[])
    try:
        for workers in [1,2,4]:
            with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
                execute(pool,traces[:32],8192,4,16)
                for bs,chunk in [(8,4096),(16,8192)]:
                    q,z,b=execute(pool,traces[:128],chunk,bs,96)
                    b.update(workers=workers,deals_per_job=bs,chunk=chunk)
                    report['bench'].append(b);print('bench',b,flush=True)
                    assert b['hash']==report['bench'][0]['hash']
                    write(OUT/'run.json',report)
        best=max(report['bench'],key=lambda y:y['rollouts_per_s'])
        report['selected']=best
        # Mark the held-out trace block independently of the physical samples.
        with ProcessPoolExecutor(best['workers'],mp_context=mp.get_context('spawn')) as pool:
            for k in range(24):
                m=traces[512*k:512*(k+1)]
                q,z,b=execute(pool,m,best['chunk'],best['deals_per_job'],128)
                p=OUT/('labels%02d.npz'%k)
                np.savez_compressed(p,q=q,z=z)
                b.update(sha=digest(p),name=p.name,elapsed=monotonic()-t)
                report['batches'].append(b);print(k,b['rollouts'],round(b['rollouts_per_s']),round(b['elapsed'],1),flush=True)
                write(OUT/'run.json',report)
        report.update(done=True,total_s=monotonic()-t)
        write(OUT/'run.json',report)
    finally:
        mon.terminate();mon.wait();log.close()
if __name__=='__main__':main()
