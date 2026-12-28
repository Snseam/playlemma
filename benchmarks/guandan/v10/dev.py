"""Fixed-seed development only; the test deals are elsewhere."""
import argparse
import json
from time import perf_counter
from benchmarks.guandan import run
from research.guandan.v9.ensemble import Player as V9
from research.guandan.v10.policy import Player
from research.guandan.v10.build import BENCH, digest, sources

CONFIGS={
    'direct':(.35,1.,0.,0.),
    'guarded':(.65,1.,.16,.015),
    'selective':(1.1,1.,.28,.025),
    'team':(.55,2.,.12,.01),
}

def main(label,start,count):
    player=Player(CONFIGS[label])
    run.PLAYERS.update(V10=player,V9=V9())
    path=BENCH/f'dev-{label}-{start}.jsonl'
    before=perf_counter()
    rows=[]
    with path.open("x") as f:
        for i in range(count):
            for side in (0,1):
                game=run.game('V10-V9',start+i,2+i%13,side)
                f.write(json.dumps(game,separators=(',',':'))+'\n')
                rows.append(game)
            if (i+1)%260==0:
                print(label,i+1,sum(g['net']>0 for g in rows),sum(g['net'] for g in rows),
                      round(perf_counter()-before,2),flush=True)
    info=dict(phase='development',parameters=CONFIGS[label],seed=start,deals=count,
              seconds=perf_counter()-before,trace=digest(path),source=sources('player'),
              networks=[digest(BENCH/n/'network.bin') for n in ('one','two')],
              result=run.summarize(rows)['V10-V9'])
    run.write_json(path.with_suffix('.json'),info)
    print(label,info['result'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label',choices=tuple(CONFIGS))
    p.add_argument('--start',type=int,default=101500001)
    p.add_argument('--deals',type=int,default=780)
    a=p.parse_args()
    main(a.label,a.start,a.deals)
