"""Frozen PP45 matches with the cross-rule runfast checkpoint."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic,process_time
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from challenge.stats import stats,verify
from .agent import Agent,ROOT
DATA=ROOT.parent/'runfast_data'
CASES={'K8':(111000001,1000),'V7':(112000001,1000)}
@lru_cache(maxsize=1)
def model():return Agent()

def opponent(v,name):
 if name=='K8':
  from challenge.match import pick
  return pick(v,'K8')[0]
 from challenge.study import load
 from challenge.confirm import BATCHES
 cfg=BATCHES['A']
 return load(cfg['weights']).choose(v,**cfg['search'])

def pair(job):
 seed,name=job;rows=[];counts=Counter();timing=[]
 for seat in (0,1):
  s=deal(seed);first=s.turn;steps=[]
  while s.winner is None:
   v=View.from_state(s)
   if len(v.actions)==1:i=0
   elif s.turn==seat:
    wall=monotonic();cpu=process_time()
    i,info=model().decide(v)
    timing.append([process_time()-cpu,monotonic()-wall])
    counts.update({k:info[k] for k in ('actions','mapped','unmapped','masked','skeletons')})
    counts.update(decisions=1,fallback=int(info['fallback']),kicker_projection=int(info['kicker_projection']),override=int(info['override']))
   else:i=opponent(v,name)
   steps.append(i);s=s.play(v.actions[i])
  rows.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],bombs=list(s.bombs),left=list(map(len,s.hands)),steps=steps))
 return dict(games=rows,coverage=dict(counts),timing=timing)

def plan(name):
 files=[ROOT/p for p in ('agent.py','infer.cpp','checkpoint.py','arena.py')]
 files+=[ROOT.parent/'pp45'/p for p in ('engine.py','player.py','belief.py')]
 files+=[ROOT.parent/'runfast_data'/'checkpoint.json']
 files+=[ROOT.parent/'challenge'/p for p in ('match.py','sim.cpp','student.py','student.cpp','agent.py','posterior.cpp')]
 files+=[ROOT.parent/'challenge_data'/'v6-4.bin']
 return dict(opponent=name,seed=CASES[name][0],deals=CASES[name][1],checkpoint='best.pt',
  sha256={str(p.relative_to(ROOT.parent)):sha256(p.read_bytes()).hexdigest() for p in files},
  source='run_fast_2p_16 69ea9c37079b0fed1e1aeb9bc81a171a3dce4eea, frozen cross-rule adapter, upstream last-card override enabled')

def results(name,write=False,recompute=0):
 folder=DATA/name
 if json.loads((folder/'plan.json').read_text())!=plan(name):raise ValueError('changed input')
 records=[json.loads(x) for x in (folder/'games.jsonl').read_text().splitlines()]
 start,n=CASES[name]
 if [x['games'][0]['seed'] for x in records]!=list(range(start,start+n)):raise ValueError('schedule')
 if recompute:
  for j in (0,len(records)//2,len(records)-1):
   actual=pair((records[j]['games'][0]['seed'],name))
   for key in ('games','coverage'):
    if actual[key]!=records[j][key]:raise ValueError(('replay mismatch',name,j,key))
 games=[x['games'] for x in records];coverage=Counter();timing=[]
 for x in records:coverage.update(x['coverage']);timing+=x['timing']
 r=stats(games);r['replay']=verify(games);r['coverage']=dict(coverage)
 r['coverage'].update(mapped_fraction=coverage['mapped']/coverage['actions'],fallback_rate=coverage['fallback']/coverage['decisions'],projection_rate=coverage['kicker_projection']/coverage['decisions'])
 r['timing']={k:dict(p50=sorted(x[i] for x in timing)[len(timing)//2],p95=sorted(x[i] for x in timing)[int(.95*len(timing))],mean=sum(x[i] for x in timing)/len(timing)) for i,k in enumerate(('cpu_seconds','wall_seconds'))}
 p=folder/'summary.json'
 if write:save(p,r)
 if json.loads(p.read_text())!=r:raise ValueError('statistics')
 print(name,r['win_rate'],r['net'],r['coverage'],flush=True)
 return r

def run(name,workers):
 folder=DATA/name;folder.mkdir(parents=True,exist_ok=True);f=folder/'plan.json';cfg=plan(name)
 if f.exists():
  if json.loads(f.read_text())!=cfg:raise ValueError('changed plan')
 else:save(f,cfg)
 log=folder/'games.jsonl';done=len(log.read_text().splitlines()) if log.exists() else 0
 seed,n=CASES[name];start=monotonic()
 with ProcessPoolExecutor(workers) as pool,log.open('a') as f:
  for j,r in enumerate(pool.map(pair,((seed+i,name) for i in range(done,n)),chunksize=5),done+1):
   f.write(json.dumps(r,separators=(',',':'))+'\n');f.flush()
   if j%100==0:print(name,j,n,round(monotonic()-start,1),flush=True)
 return results(name,True)

if __name__=='__main__':
 ap=ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--recompute',type=int,default=0);ap.add_argument('--opponent',choices=list(CASES));a=ap.parse_args()
 for name in CASES:
  if a.opponent and name!=a.opponent:continue
  run(name,a.workers) if a.run else results(name,recompute=a.recompute)
