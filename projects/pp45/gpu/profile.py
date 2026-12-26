"""Identical public-card challenge on a parallel CPU reference and the T4 path."""
import json,sys,hashlib,subprocess,os
from time import perf_counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from argparse import ArgumentParser
from compact.contest import pair
from challenge.stats import verify
from .league import DEFAULT,save


def reference(seeds,path,workers):
    config=dict(opponent='K8',search=dict(DEFAULT))
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool,path.open('x') as f:
        for row in pool.map(pair,((n,config) for n in seeds),chunksize=5):
            f.write(json.dumps(row,separators=(',',':'))+'\n')
        f.flush()
    return perf_counter()-t


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=224500001)
    ap.add_argument('--deals',type=int,default=384)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--workers',type=int,default=7)
    ap.add_argument('--batch',type=int,default=192)
    ap.add_argument('--out',type=Path,default=Path('gpu_data/parallel'))
    a=ap.parse_args()
    from statistics import median
    if min(a.deals,a.repeats,a.batch,a.workers)<=0:ap.error('positive counts required')
    a.out.mkdir(exist_ok=False,parents=True)
    seeds=range(a.seed,a.seed+a.deals)
    times={'cpu':[],'gpu':[]}
    rows=[];h=None
    for i in range(a.repeats):
        row={}
        for mode in (['cpu','gpu'] if i%2==0 else ['gpu','cpu']):
            if mode=='cpu':
                f=a.out/f'cpu-{i}.jsonl'
                elapsed=reference(seeds,f,a.workers)
            else:
                dest=a.out.parent/(a.out.name+'-gpu-'+str(i))
                subprocess.run([sys.executable,'-B','-m','gpu.league','--fast','--seed',str(a.seed),
                      '--deals',str(a.deals),'--workers',str(a.workers-1),'--batch-deals',str(a.batch),'--out',str(dest)],check=True)
                f=dest/'games.jsonl'
                elapsed=json.loads((dest/'summary.json').read_text())['performance']['seconds']
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            if h is None:h=digest
            if digest!=h:raise ArithmeticError('Full CPU and GPU match traces differ')
            row[mode]=dict(seconds=elapsed,games_per_second=2*a.deals/elapsed)
            times[mode].append(elapsed)
            print(mode,i,row[mode],flush=True)
        rows.append(row)
    checked=verify([json.loads(line) for line in (a.out/'cpu-0.jsonl').read_text().splitlines()])
    summary=dict(deals=a.deals,seed=a.seed,repeats=a.repeats,cpu_workers=a.workers,opponent_workers=a.workers-1,
        seat_swapped=True,identical_sha256=h,verified=checked,rows=rows,
        cpu_median_seconds=median(times['cpu']),gpu_median_seconds=median(times['gpu']),
        cpu_games_per_second=2*a.deals/median(times['cpu']),gpu_games_per_second=2*a.deals/median(times['gpu']),
        speedup=median(times['cpu'])/median(times['gpu']),
        scope='Same K8, V9 and deals. Original CPU independent game workers versus one GPU batch driver and CPU opponent workers. Includes workers, games, journal and pool shutdown. Excludes final statistics, interpreter startup and model/driver setup in parent.')
    save(a.out/'comparison.json',summary)
    print('profile',json.dumps(summary),flush=True)


if __name__=='__main__':main()
