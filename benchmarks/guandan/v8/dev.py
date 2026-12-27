"""Development-only matches. No trace here is read by a learner."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.frontier.external import DanZero, DanLM
from research.guandan.v8.native import Actor, CACHE, source_id, digest

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('checkpoint',type=int)
    p.add_argument('--samples',type=int,default=0)
    p.add_argument('--broad',action='store_true')
    p.add_argument('--critic',action='store_true')
    p.add_argument('--count',type=int,default=78)
    p.add_argument('--seed',type=int,default=88200001)
    p.add_argument('--opponents',nargs='+',choices=('DanZero','DanLM'),default=['DanZero','DanLM'])
    p.add_argument('--label',default='pilot')
    args=p.parse_args()
    weights=CACHE/args.run/f'actor-{args.checkpoint}.bin'
    if args.samples:
        from research.guandan.v8.search import Search
        actor=Search(weights,args.samples,broad=args.broad,critic=args.critic)
    else:
        actor=Actor(weights)
    run.PLAYERS.update(V8=actor)
    for name in args.opponents:
        key=f'{args.label}-{args.run}-{args.checkpoint}-{args.samples}-{name}'
        run.PLAYERS[name]=DanZero() if name=='DanZero' else DanLM()
        start=perf_counter()
        rows=[]
        with (HERE/(key+'.jsonl')).open('x') as f:
            for j in range(args.count):
                for side in range(2):
                    row=run.game('V8-'+name,args.seed+j,2+j%13,side)
                    f.write(json.dumps(row,separators=(',',':'))+'\n')
                    rows.append(row)
                if j%26==25:
                    print(key,j+1,sum(r['net']>0 for r in rows),sum(r['net'] for r in rows),
                          round(perf_counter()-start,2),flush=True)
        record=dict(phase='development',definition=vars(args),source=source_id(),
                    actor_sha256=digest(weights),elapsed=perf_counter()-start,summary=run.summarize(rows))
        run.write_json(HERE/(key+'.json'),record)
        print(record['summary'],flush=True)

if __name__=='__main__':
    main()
