"""Lightweight screening. Records complete games, never used as formal evidence."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,math,statistics,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from . import arena
from pp45.arena import save
from challenge.stats import verify
def trial(name,cfg,op,start,n,workers=7):
    if not (655000000<=start<=669900000 and start+n<670000000):raise ValueError(start)
    begin=time.monotonic()
    d=Path('v11_data/dev')/(name+'-'+op)
    d.mkdir(exist_ok=False,parents=True)
    a=dict(model='V11',**cfg);b=dict(model=op,mode='time')
    arena._init(a,b)
    save(d/'spec.json',dict(first=a,second=b,start=start,deals=n,sources=arena._sources(),exploratory=True))
    pairs=[]
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),initializer=arena._init,initargs=(a,b)) as pool,(d/'games.jsonl').open('w') as f:
        for pair in pool.map(arena._pair,range(start,start+n),chunksize=8):
            f.write(json.dumps(pair,separators=(',',':'))+'\n')
            pairs.append(pair)
    audit=verify(pairs)
    def summary(v):
        x=statistics.mean(v);e=1.96*statistics.stdev(v)/math.sqrt(n)
        return [round(v,6) for v in (x,x-e,x+e)]
    win=summary([sum(g['seat']==g['winner'] for g in p)/2 for p in pairs])
    net=summary([sum(g['score'] for g in p)/2 for p in pairs])
    result=dict(name=name,op=op,n=n,win=win,net=net,audit=audit,elapsed=round(time.monotonic()-begin,2))
    save(d/'result.json',result);print(name,op,n,win,net,result['elapsed'],flush=True)
if __name__=='__main__':
    jobs=json.loads(Path(sys.argv[1]).read_text())
    for r in jobs:trial(**r)
