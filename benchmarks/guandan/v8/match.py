"""Blinded two-opponent evaluation of a frozen, independently trained GD108 actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from math import comb
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.frontier import external
from research.guandan.v8.native import BASE, ROOT, digest
from research.guandan.v8.search import Search
from projects.guandan.game import RULES

HERE=Path(__file__).resolve().parent
PARAMETERS=HERE/'a1/actor-2000.bin'
LOCK=HERE/'protocol.json'
SCHEDULE={'DanZero':(88610001,260),'DanLM':(88620001,1040)}
SETTINGS=dict(samples=48,broad=True,critic=True,beta=.62,anchor=1.0)
REPS=12000
BOOT=88600000

def utc():
    return datetime.now(timezone.utc).isoformat()

def policy():
    return Search(PARAMETERS,**SETTINGS)

def manifest():
    files=[ROOT/p for p in ('projects/guandan/cards.py','projects/guandan/game.py',
             'engines/guandan/endgame.py','benchmarks/guandan/run.py',
             'benchmarks/guandan/frontier/external.py')]
    files.extend(p for p in BASE.iterdir() if p.suffix in ('.py','.hpp','.cpp'))
    files.extend(p for p in HERE.rglob('*') if p.is_file() and
                 (p.suffix in ('.py','.bin') or p.parent.name in ('a1','a2') or
                  p.name.startswith(('calibrated-','pilot-','breadth-','wider-','repeat-'))))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}

def definition():
    return dict(rules=RULES,policy='V8',weights=str(PARAMETERS.relative_to(ROOT)),
                opponents=['DanZero DMC (wintest)','DanLM v1 (linux inference / local legal list)'],
                seed_start_and_deals={n:list(v) for n,v in SCHEDULE.items()},
                level='2 + offset % 13',sides=[0,1],settings=SETTINGS,
                endpoint='For EACH opponent require BOTH marginal 95% lower bounds to exceed '
                         '0 for mean signed team levels and 0.5 for first-out team fraction. '
                         'One pre-planned intersection; no interim selection or extension.',
                bootstrap=dict(unit='whole pair',seed=BOOT,reps=REPS,method='percentile'),
                secondaries='Bonferroni 98.75% marginal intervals, two-sided sign test of non-split pairs',
                verify='replay all traces and rerun offsets 0, 1, 2 and every 100th offset for both assignments',
                files=manifest(),external={k:v[1] for k,v in external.FILES.items()
                  if k.startswith('lm/') or k=='dz/q_network.ckpt'})

def verify_lock():
    frozen=json.loads(LOCK.read_text())
    if frozen['definition']!=definition():
        raise ValueError('code, models, development data or protocol changed')
    return frozen

def freeze():
    if LOCK.exists() or any(HERE.glob('heldout-*')):
        raise FileExistsError('accepted plan and prior matches are immutable')
    policy()
    external.DanZero()
    lm=external.DanLM().check()
    rec=dict(utc=utc(),definition=definition(),danlm_fixtures=lm,
             environment=dict(platform=platform.platform(),numpy=np.__version__,
               python=platform.python_version(),compiler=subprocess.check_output(
               ['clang++','--version'],text=True).splitlines()[0]))
    run.write_json(LOCK,rec)
    print('frozen',digest(LOCK),lm,flush=True)

def actual(name):
    if 'V8' not in run.PLAYERS:run.PLAYERS['V8']=policy()
    if name not in run.PLAYERS:
        run.PLAYERS[name]=(external.DanZero if name=='DanZero' else external.DanLM)()
    return run.PLAYERS['V8']

def pair(case):
    name,index=case
    actor=actual(name)
    before=(actor.rollouts,actor.changed,actor.proofs)
    games=[run.game('V8-'+name,SCHEDULE[name][0]+index,2+index%13,side) for side in (0,1)]
    return dict(index=index,games=games,rollouts=actor.rollouts-before[0],
                search_changes=actor.changed-before[1],duel_certificates=actor.proofs-before[2])

def stats(rows):
    result=np.array([[g['net'] for g in r['games']] for r in rows])
    pair_net=result.mean(axis=1)
    pair_win=(result>0).mean(axis=1)
    paired=np.stack([pair_win,pair_net],axis=1)
    rng=np.random.default_rng(BOOT)
    boot=[]
    for i in range(0,REPS,200):
        indices=rng.integers(len(rows),size=(min(200,REPS-i),len(rows)))
        boot.append(paired[indices].mean(axis=1))
    samples=np.concatenate(boot)
    limits=np.quantile(samples,[.00625,.025,.975,.99375],axis=0)
    summary={}
    for i,key in enumerate(('win','net')):
        summary[key]=dict(mean=float(paired[:,i].mean()),ci95=limits[1:3,i].tolist(),
                          ci9875=limits[[0,3],i].tolist())
    hi=int((pair_win==1).sum())
    lo=int((pair_win==0).sum())
    p=min(1.,2*sum(comb(hi+lo,k) for k in range(min(hi,lo)+1))/(1<<(hi+lo)))
    times=np.array([g['policy_ns'] for row in rows for g in row['games']])
    counts=np.array([g['decisions'] for row in rows for g in row['games']])
    return dict(summary,deals=len(rows),games=result.size,wins=int((result>0).sum()),
                total_net=int(result.sum()),sweeps=hi,splits=len(rows)-hi-lo,swept=lo,
                sign_p=p,pass_gate=bool(limits[1,0]>.5 and limits[1,1]>0),
                pass_bonferroni=bool(limits[0,0]>.5 and limits[0,1]>0),
                decisions=counts.sum(0).tolist(),
                policy_us_per_action=(times.sum(0)/counts.sum(0)/1000).tolist(),
                totals={k:sum(row[k] for row in rows) for k in
                        ('rollouts','search_changes','duel_certificates')},
                net_histogram={str(v):int((result==v).sum()) for v in (-3,-2,-1,1,2,3)})

def paths(name):
    return HERE/f'heldout-{name}.jsonl',HERE/f'heldout-{name}.json'

def play(workers):
    verify_lock()
    if any(p.exists() for name in SCHEDULE for p in paths(name)):
        raise FileExistsError('no overwrite of frozen matches')
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        for name,(_,count) in SCHEDULE.items():
            path,report=paths(name)
            start=utc()
            t0=perf_counter()
            rows=[]
            with path.open('x') as f:
                for row in pool.map(pair,((name,i) for i in range(count)),chunksize=2):
                    rows.append(row)
                    f.write(json.dumps(row,separators=(',',':'))+'\n')
                    if len(rows)%52==0:
                        f.flush()
                        print(name,len(rows),count,round(perf_counter()-t0,2),flush=True)
            elapsed=perf_counter()-t0
            verify_lock()
            result=stats(rows)
            run.write_json(report,dict(start=start,end=utc(),workers=workers,seconds=elapsed,
               protocol=digest(LOCK),sha256=digest(path),opponent=name,results=result))
            print(name,'done',digest(report),flush=True)

def check(recompute):
    verify_lock()
    for name,(start,count) in SCHEDULE.items():
        path,report=paths(name)
        data=json.loads(report.read_text())
        if (data['sha256']!=digest(path) or data['protocol']!=digest(LOCK) or
            data['opponent']!=name or not data['seconds']>0):
            raise ValueError('trace or lock mismatch')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        checked=0
        for i,row in zip(range(count),rows,strict=True):
            if i!=row['index'] or len(row['games'])!=2:
                raise ValueError('broken pair')
            for side,g in enumerate(row['games']):
                replay=run.game('V8-'+name,start+i,2+i%13,side,replay=g['moves'])
                if min(g['policy_ns'])<=0 or any(g[k]!=replay[k] for k in replay if k!='policy_ns'):
                    raise ValueError(('trace',name,i,side))
            if recompute=='full' or (recompute=='sample' and (i<3 or i%100==0)):
                fresh=pair((name,i))
                for a,b in zip(fresh['games'],row['games'],strict=True):
                    a['policy_ns']=b['policy_ns']
                if fresh!=row:raise ValueError(('policy',name,i))
                checked+=2
        if data['results']!=stats(rows):
            raise ValueError('aggregate mismatch')
        print(name,'replayed',2*count,'policy recomputations',checked,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','play','check','sample','full'))
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='play':play(a.workers)
    else:check(a.stage)
