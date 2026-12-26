"""End-to-end T4 game throughput across independent public-view game batches."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import time,perf_counter
import argparse,json,multiprocessing,subprocess
from .batch import Batch,Game,View,ending,save,verify

def play(spec):
    cfg,begin,n,batch=spec
    player=Batch(cfg)
    pairs=[]
    for off in range(0,n,batch):
        games=[Game(seed,seat) for seed in range(begin+off,begin+min(n,off+batch)) for seat in (0,1)]
        while True:
            active=[]
            for g in games:
                while g.state.winner is None and len(g.state.actions())==1:g.play(0)
                if g.state.winner is None:active.append(g)
            if not active:break
            ids=player.choose([(View.from_state(g.state),g.state.turn==g.seat) for g in active])
            for g,i in zip(active,ids,strict=True):g.play(i)
        pairs.extend([[a.record(),b.record()] for a,b in zip(games[::2],games[1::2],strict=True)])
    return pairs,player.totals

def split(plan,workers):
    n=plan['deals'];start=plan['start'];batch=plan['batch']
    if not (0<workers<=min(8,n)) or n%batch:raise ValueError('Bad split')
    chunks=n//batch
    if workers>chunks:raise ValueError('Too many shards')
    edges=[start+chunks*i//workers*batch for i in range(workers+1)]
    return [(plan['cfg'],a,b-a,batch) for a,b in zip(edges,edges[1:])]

def trial(plan,expected,count):
    parts=split(plan,count)
    t0=time();t=perf_counter()
    if count==1:
        with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn')) as pool:
            blocks=[pool.submit(play,parts[0]).result()]
    else:
        with ProcessPoolExecutor(count,mp_context=multiprocessing.get_context('spawn')) as pool:
            blocks=list(pool.map(play,parts))
    pairs=[pair for block,_ in blocks for pair in block]
    sec=perf_counter()-t;end=time()
    totals={k:sum(x[k] for _,x in blocks) for k in expected['totals']}
    digest=sha256(b''.join((json.dumps(p,separators=(',',':'))+'\n').encode() for p in pairs)).hexdigest()
    if digest!=expected['sha256'] or totals!=expected['totals']:raise ValueError((count,digest,totals))
    return dict(workers=count,begin=t0,end=end,elapsed=sec,games_per_second=len(pairs)*2/sec,
                totals=totals,sha256=digest,audit=verify(pairs))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--counts',nargs='+',type=int,default=[1,2,4,8,4,2,1])
    ap.add_argument('--out',type=Path,default=Path('v11_data/parallel'))
    a=ap.parse_args();base=Path('v11_data/cuda')
    plan=json.loads((base/'plan.json').read_text());expected=json.loads((base/'report.json').read_text())
    if sha256(Path('v11/batch.py').read_bytes()).hexdigest()!=plan['code']:raise ValueError('Changed batch policy')
    if sha256((base/'games.jsonl').read_bytes()).hexdigest()!=expected['sha256']:raise ValueError('Baseline journal')
    if json.loads(Path('v11_data/selected/player.json').read_text())!=plan['cfg']:raise ValueError('Policy')
    for i in a.counts:split(plan,i)
    from .posterior import build
    ending.build();build()
    out=a.out;out.mkdir(exist_ok=False,parents=True)
    result=dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),deals=plan['deals'],counts=a.counts,
        method='Same independent CUDA games. Includes spawn, loading, full play and teardown. Excludes compilation, referee replay and serialization.',trials=[])
    save(out/'plan.json',result)
    with (out/'telemetry.csv').open('w') as log:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','500'],stdout=log)
        try:
            for count in a.counts:
                row=trial(plan,expected,count);result['trials'].append(row)
                save(out/'progress.json',result)
                print(count,round(row['elapsed'],3),round(row['games_per_second'],2),row['sha256'][:12],flush=True)
        finally:monitor.terminate();monitor.wait()
    result['median_seconds']={str(n):median(r['elapsed'] for r in result['trials'] if r['workers']==n) for n in sorted(set(a.counts))}
    save(out/'report.json',result);print('PARALLEL_OK',flush=True)
if __name__=='__main__':main()
