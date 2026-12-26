"""Audit archived PP45 records and inference parity without executing a model."""
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import json
from pp45.arena import save
from pp45.engine import deal
from challenge.stats import verify
from .arena import CASES,DATA,results
from .agent import semantics

def main():
 ap=ArgumentParser(description=__doc__);ap.add_argument('--write',action='store_true');ap.add_argument('--recompute',type=int,default=0);a=ap.parse_args()
 report={};unmapped=[];total=Counter()
 for name in CASES:
  r=results(name,recompute=a.recompute)
  file=DATA/name/'games.jsonl'
  coverage=Counter()
  for line in file.read_text().splitlines():
   row=json.loads(line)
   for g in row['games']:
    s=deal(g['seed'])
    for idx in g['steps']:
     acts=s.actions()
     if s.turn==g['seat'] and len(acts)>1:
      covered=sum(bool(semantics(m)) for m in acts)
      heads=set(head for m in acts for head,_,_ in semantics(m))
      coverage.update(actions=len(acts),mapped=covered,unmapped=len(acts)-covered,masked=294-len(heads),skeletons=len(heads),decisions=1)
      if not heads:coverage.update(fallback=1)
      for i,m in enumerate(acts):
       if not semantics(m):unmapped.append(dict(opponent=name,seed=g['seed'],seat=g['seat'],ply=len(s.history)+1,hand=list(s.hands[s.turn]),kind=m.kind,cards=list(m.cards),selected=i==idx))
     s=s.play(acts[idx])
  for k in ('actions','mapped','unmapped','masked','skeletons','decisions','fallback'):
   if coverage[k]!=r['coverage'][k]:raise ValueError(('mapping mismatch',name,k))
  report[name]=dict(file_sha256=sha256(file.read_bytes()).hexdigest(),replay=r['replay'],coverage=r['coverage'])
  total.update(r['replay'])
 result=dict(cases=report,totals={k:total[k] for k in ('deals','games','actions','model_or_policy_choices','forced')},unmapped_actions=unmapped)
 path=DATA/'verified.json'
 if a.write:save(path,result)
 if json.loads(path.read_text())!=result:raise ValueError('audit changed')
 print(result['totals'],flush=True)
if __name__=='__main__':main()
