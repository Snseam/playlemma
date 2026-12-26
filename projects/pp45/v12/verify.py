"""Reproduce paired estimates, corrected intervals, counters and PP45 scores from disk."""
import json,sys,random
from collections import Counter
import numpy as np
from .player import load_spec,HASHES
from .contest import digest,ROOT,require,save
from .audit import read,D
from . import contest,match
def corrected(values):
    vals,counts=np.unique(values,return_counts=True)
    x=np.random.default_rng(9864031).multinomial(len(values),counts/len(values),size=100000)
    p=.025/24
    return np.quantile((x@vals)/len(values),[p,1-p]).tolist()
def same_play(a,b):
    # A worker only creates the optional exact counter upon its first solve.
    return a['games']==b['games'] and all(Counter(x)==Counter(y) for x,y in zip(a['counts'],b['counts'],strict=True))
def recheck(mode,name,live=False):
    mod=contest if mode=='pure' else match
    folder=D/('formal-'+mode)
    spec=load_spec(mode)
    m=next(x for x in spec['matches'] if x['name']==name)
    require(m['first']==spec['matches'][0]['first'] and m['second']==dict(mode=mode,model=name[:-2]),name)
    for path,h in spec['files'].items():
        if live or '/cache/' not in path:require(digest(ROOT/path)==h,path)
    require(read(folder/'protocol.json')['contest_sha256']==digest(mod.__file__),mode)
    d=folder/name
    rows=mod.read_records(d/'games.jsonl',m)
    res=mod.summarize(d,m)
    require(read(d/'summary.json')==res,'statistics mismatch')
    if live:
        mod._init(m['first'],m['second'])
        for row in random.Random(51412).sample(rows,12):
            require(same_play(row,mod._pair(row['games'][0]['seed'])),'decision mismatch')
    win=[sum(g['winner']==g['seat'] for g in r['games'])/2 for r in rows]
    net=[sum(g['score'] for g in r['games'])/2 for r in rows]
    w=corrected(win);s=corrected(net)
    return dict(name=name,mode=mode,games=res['games'],wins=res['wins'],total_net=res['total_net'],
        win=res['win_rate'],net=res['net'],passed=res['passed'],win_adjusted=w,net_adjusted=s,adjusted_pass=w[0]>.5 and s[0]>0,
        counts=res['counts'],sha256=res['games_sha256'],replay=res['replay'],rescored=24 if live else 0)
def timing():
    from v10 import measure
    p=D/'formal-time'
    s=load_spec('time');r=read(p/'timing.json');b=read(p/'budget.json')
    require(b['timing']==digest(p/'timing.json') and r['config']['V12']==s['matches'][0]['first'],'timing lock')
    require(r['seed']==s['timing']['seed'] and r['per_stratum']==s['timing']['n'],'timing seeds')
    expected=measure.corpus(r['seed'],r['per_stratum'],0)['positions']
    for a,z in zip(expected,r['rows'],strict=True):
        require((a['seed'],a['ply'])==(z['seed'],z['ply']) and sorted(z['order'])==['K48','V11','V12'],'timing views')
    y={k:measure._summary(r['rows'],k,20.) for k in r['config']}
    require(y==r['summary'] and b['passed'] and all(y['V12'][key]['mean_ms']<=y[k][key]['mean_ms'] for k in ['V11','K48'] for key in ['thread_cpu_ms','wall_ms']),'time budget')
    return y
def main():
    live='--live' in sys.argv
    modes=[m for m in HASHES if m in sys.argv] or list(HASHES)
    for mode in modes:
        folder=D/('formal-'+mode)
        full=read(folder/'summary.json')
        require(full['protocol_sha256']==HASHES[mode],'protocol')
        data={}
        for m in load_spec(mode)['matches']:
            name=m['name'];row=recheck(mode,name,live)
            require(full['matches'][name]==read(folder/name/'summary.json'),'aggregate')
            data[name]=row
            print(mode,name,row['win']['mean'],row['net']['mean'],row['passed'],row['adjusted_pass'],flush=True)
        require(full['passed']==all(r['passed'] for r in data.values()),'pass flag')
        out=dict(matches=data,passed=full['passed'],verified=True)
        if mode=='time':out.update(timing=timing())
        if live:save(folder/'audit.json',out)
if __name__=='__main__':main()
