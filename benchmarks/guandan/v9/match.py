"""One frozen no-search challenge against DanLM v1 on new paired GD108 deals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from math import comb
from multiprocessing import get_context
import platform
import subprocess
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.frontier import external
from projects.guandan.game import RULES
from research.guandan.v9.build import BASE, BENCH, ROOT, digest
from research.guandan.v9.ensemble import Player, DEFAULT, SECOND

LOCK=BENCH/'protocol.json'
TRACE=BENCH/'heldout-DanLM.jsonl'
REPORT=TRACE.with_suffix('.json')
START=91600001
DEALS=1560
BOOT=91500001
REPS=16000
PAIR='V9-DanLM'

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def manifest():
    files=[ROOT/p for p in ('projects/guandan/cards.py','projects/guandan/game.py',
                            'benchmarks/guandan/run.py','benchmarks/guandan/frontier/external.py')]
    files.extend(BASE.parent/'v8'/n for n in ('cards.hpp','policy.hpp','counter.hpp',
                                              'value.hpp','belief.hpp','search.cpp'))
    files.extend(BENCH.parent/'v8/a1'/n for n in ('actor-2000.bin','belief.bin','return.bin'))
    files.extend(f for f in BASE.iterdir() if f.suffix in ('.py','.cpp','.hpp'))
    files.extend(f for f in BENCH.rglob('*') if f.is_file() and
                 (f.suffix in ('.py','.bin') or f.name.startswith('dev-')
                  or f.parent.name in ('s1','s2') or f.name in ('model.json','tests.txt')))
    return {str(f.relative_to(ROOT)):digest(f) for f in sorted(files)}

def definition():
    return dict(rules=RULES,challenger='V9 deterministic feed-forward, no rollouts or solver',
                weights=[str(p.relative_to(ROOT)) for p in (DEFAULT,SECOND)],opponent='DanLM v1, public Linux CPU implementation, GD108-v1 legal moves',
                seeds=dict(start=START,count=DEALS,level='2 + offset % 13',sides=[0,1]),
                primary='Both marginal paired 95% lower limits must exceed parity: head-out > 0.5 AND signed team levels > 0. No interim selection, no extension.',
                bootstrap=dict(unit='one deal, both team assignments',reps=REPS,seed=BOOT,kind='percentile'),
                additional='Bonferroni marginal 97.5% intervals, two-sided exact sign test on non-split pairs',
                verification='Replay every action and recompute every V9 decision. Recompute DanLM at offsets 0,1,2 and multiples of 100 for both assignments.',
                files=manifest(),external={name:v[1] for name,v in external.FILES.items() if name.startswith('lm/')})

def verify():
    if json.loads(LOCK.read_text())['definition']!=definition():
        raise ValueError('frozen files, schedule or model changed')

def freeze():
    if any(p.exists() for p in (LOCK,TRACE,REPORT)):
        raise FileExistsError('no changes to an existing lock or match')
    Player()
    checks=external.DanLM().check()
    model=json.loads((BENCH/'model.json').read_text())
    if digest(DEFAULT)!=model['weights'] or digest(SECOND)!=model['secondary_sha256']:
        raise ValueError('model digest mismatch')
    env=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
             compiler=subprocess.check_output(['clang++','--version'],text=True).splitlines()[0])
    run.write_json(LOCK,dict(utc=timestamp(),definition=definition(),danlm_fixtures=checks,environment=env))
    print('frozen',digest(LOCK),checks,flush=True)

def paired(i):
    if 'V9' not in run.PLAYERS:run.PLAYERS['V9']=Player()
    if 'DanLM' not in run.PLAYERS:run.PLAYERS['DanLM']=external.DanLM()
    return dict(index=i,games=[run.game(PAIR,START+i,2+i%13,side) for side in (0,1)])

def stats(rows):
    net=np.array([[g['net'] for g in r['games']] for r in rows])
    win=(net>0).mean(1)
    pairs=np.column_stack((win,net.mean(1)))
    rng=np.random.default_rng(BOOT)
    means=[]
    for i in range(0,REPS,200):
        draw=rng.integers(len(rows),size=(min(REPS-i,200),len(rows)))
        means.append(pairs[draw].mean(1))
    lo97,lo,hi,hi97=np.quantile(np.concatenate(means),[.0125,.025,.975,.9875],axis=0)
    result={k:dict(mean=float(pairs[:,i].mean()),ci95=[float(lo[i]),float(hi[i])],
                   ci975=[float(lo97[i]),float(hi97[i])]) for i,k in enumerate(('win','net'))}
    a,b=int((win==1).sum()),int((win==0).sum())
    sign=min(1.,2*sum(comb(a+b,j) for j in range(min(a,b)+1))/(1<<(a+b)))
    actions=np.array([g['decisions'] for row in rows for g in row['games']]).sum(0)
    times=np.array([g['policy_ns'] for row in rows for g in row['games']]).sum(0)
    return dict(result,deals=len(rows),games=int(net.size),wins=int((net>0).sum()),
                total_net=int(net.sum()),sweeps=a,swept=b,splits=len(rows)-a-b,sign_p=sign,
                pass_gate=bool(lo[0]>.5 and lo[1]>0),pass_bonferroni=bool(lo97[0]>.5 and lo97[1]>0),
                decisions=actions.tolist(),policy_us_per_action=(times/actions/1000).tolist(),
                net_histogram={str(k):int((net==k).sum()) for k in (-3,-2,-1,1,2,3)})

def play(workers):
    verify()
    if TRACE.exists() or REPORT.exists():raise FileExistsError('no overwrites')
    rows=[]
    start=timestamp()
    before=perf_counter()
    with TRACE.open('x') as f,ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        for row in pool.map(paired,range(DEALS),chunksize=2):
            rows.append(row)
            f.write(json.dumps(row,separators=(',',':'))+'\n')
            if len(rows)%104==0:
                f.flush()
                print(len(rows),DEALS,round(perf_counter()-before,2),flush=True)
    elapsed=perf_counter()-before
    verify()
    run.write_json(REPORT,dict(start=start,end=timestamp(),workers=workers,seconds=elapsed,
                              opponent='DanLM',sha256=digest(TRACE),protocol=digest(LOCK),
                              results=stats(rows)))
    print('complete',digest(REPORT),flush=True)

def check(scope):
    verify()
    stored=json.loads(REPORT.read_text())
    if stored['sha256']!=digest(TRACE) or stored['protocol']!=digest(LOCK):
        raise ValueError('trace integrity')
    rows=[json.loads(line) for line in TRACE.read_text().splitlines()]
    if stored['results']!=stats(rows):
        raise ValueError('summary mismatch')
    verified=decisions=challenger=challenged=0
    if scope!='check':
        v9=Player()
        lm=external.DanLM() if scope in ('sample','full') else None
    for i,row in zip(range(DEALS),rows,strict=True):
        if row['index']!=i:raise ValueError('index')
        selected=scope=='full' or scope=='sample' and (i<3 or i%100==0)
        for side,g in zip((0,1),row['games'],strict=True):
            seed=START+i
            level=2+i%13
            t=run.deal(seed,level)
            counts=[0,0]
            for action in g['moves']:
                if t.turn is None:raise ValueError('excess action')
                role=(t.turn%2)^side
                if scope!='check' and (role==0 or selected):
                    actor=v9 if role==0 else lm
                    if actor(t.observe())!=action:raise ValueError(('policy',i,side,len(t.history)))
                    challenger+=role==0
                    challenged+=role==1
                counts[role]+=1
                decisions+=1
                t=t.play(action)
            if (t.turn is not None or g['decisions']!=counts or min(g['policy_ns'])<=0 or
                any(g[k]!=value for k,value in dict(seed=seed,level=level,side=side,pair=PAIR,
                    order=list(t.order),net=t.scores[side]).items())):
                raise ValueError(('invalid game',i,side))
            verified+=int(selected)
    print('replay',2*len(rows),'actions',decisions,'V9 recomputed',challenger,
          'DanLM recomputed',challenged,'opponent games',verified,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','play','check','student','sample','full'))
    parser.add_argument('--workers',type=int,default=2,choices=(1,2))
    a=parser.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='play':play(a.workers)
    else:check(a.stage)
