"""Exploratory matches only. No external games are input to training."""
import argparse
import json
from hashlib import sha256
from time import perf_counter
import struct

from benchmarks.guandan import run
from benchmarks.guandan.frontier.external import DanLM
from research.guandan.v8.native import Actor
from research.guandan.v9.policy import Student
from research.guandan.v9.build import BENCH, BASE, PARENT, digest, sources, library
from research.guandan.v9.export import bundle

def player(name,config):
    if name=='mean':
        from research.guandan.v9.ensemble import Player, SECOND, DEFAULT
        if config!=7:
            raise ValueError('frozen ensemble uses configuration 7')
        return Player(),sha256(DEFAULT.read_bytes()+SECOND.read_bytes()).hexdigest()
    if name=='base':
        prior=(PARENT/'actor-2000.bin').read_bytes()+(PARENT/'return.bin').read_bytes()
        blank=bytes(library('student').parameter_bytes()-len(prior)-20)
        model=prior+blank+struct.pack('<5f',0,.1,1,0,0)
    else:
        model=bundle(name,config)
    return Student(model),sha256(model).hexdigest()

def main(name,config,opponent,count,start):
    p,identity=player(name,config)
    run.PLAYERS.update(V9=p)
    run.PLAYERS[opponent]=DanLM() if opponent=='DanLM' else Actor(PARENT/'actor-2000.bin')
    pair=f'V9-{opponent}'
    fname=f'dev-{name}-{config}-{opponent}-{start}'
    path=BENCH/f'{fname}.jsonl'
    results=[]
    before=perf_counter()
    with path.open('x') as f:
        for offset in range(count):
            for side in (0,1):
                game=run.game(pair,start+offset,2+offset%13,side)
                results.append(game)
                f.write(json.dumps(game,separators=(',',':'))+'\n')
            if (offset+1)%52==0:
                print(fname,offset+1,sum(g['net']>0 for g in results),sum(g['net'] for g in results),
                      round(perf_counter()-before,2),flush=True)
    meta=dict(phase='development',run=name,config=config,weights=identity,
              seed=start,deals=count,seconds=perf_counter()-before,log=digest(path),
              native=sources('student'),policy=digest(BASE/'policy.py'),
              summary=run.summarize(results)[pair])
    run.write_json(BENCH/f'{fname}.json',meta)
    print(fname,meta['summary'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('config',type=int)
    a.add_argument('--opponent',choices=('DanLM','V8fast'),default='DanLM')
    a.add_argument('--deals',type=int,default=156)
    a.add_argument('--start',type=int,default=91310001)
    args=a.parse_args()
    main(args.name,args.config,args.opponent,args.deals,args.start)
