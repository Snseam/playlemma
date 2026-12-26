"""Registered, resumable paired PP45 matches with per-policy search counters.

Examples (JSON files contain the same schema accepted by register):
  python -m v12.contest register OUT --spec spec.json
  python -m v12.contest run OUT --workers 4
  python -m v12.contest replay OUT

Formal timing eligibility is established separately by the caller. Register all
modes, opponents and batches together before running any registered match.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
import fcntl,json,multiprocessing
from pathlib import Path
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from challenge.stats import stats,verify

ROOT=Path(__file__).resolve().parents[1]
_PLAYERS=None

def digest(path):return sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def canonical(x):return json.loads(json.dumps(x,sort_keys=True,allow_nan=False))
def _factory(cfg):return import_module('v12.policy').make(cfg)
def _init(a,b):
    global _PLAYERS
    _PLAYERS=(_factory(a),_factory(b))

def counts(fn):
    x=dict(fn.counts)
    require(all(isinstance(k,str) and type(v) is int and v>=0 for k,v in x.items()),'Invalid policy counters')
    require('rollouts' in x and 'searches' in x,'Missing rollout/search counters')
    return Counter(x)

def _pair(seed):
    records=[];totals=[Counter(rollouts=0,searches=0),Counter(rollouts=0,searches=0)]
    for seat in (0,1):
        s=deal(seed);first=s.turn;steps=[]
        while s.winner is None:
            v=View.from_state(s);owner=int(v.seat!=seat)
            if len(v.actions)==1:i=0
            else:
                f=_PLAYERS[owner];before=counts(f);i=f(v);after=counts(f)
                require(all(after[k]>=before[k] for k in before.keys()|after.keys()),'Counters went backwards')
                totals[owner].update({k:after[k]-before[k] for k in before.keys()|after.keys()})
            require(type(i) is int and 0<=i<len(v.actions),'Illegal action')
            steps.append(i);s=s.play(v.actions[i])
        records.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],
                            left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps))
    return dict(games=records,counts=[dict(x) for x in totals])

@contextmanager
def lock(out):
    with (out/'.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Contest already running') from None
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def validate(spec):
    s=canonical(spec)
    require(s.get('purpose') in ('development','formal'),'Specify development or formal purpose')
    require(isinstance(s.get('matches'),list) and s['matches'],'No matches')
    names=set();ranges={}
    for m in s['matches']:
        require(set(m)=={'name','first','second','seed','deals','batch'},'Unexpected match fields')
        name=m['name']
        require(isinstance(name,str) and name and all(c.isalnum() or c in '-_' for c in name) and name not in names,'Bad or repeated name')
        names.add(name)
        require(type(m['seed']) is int and m['seed']>=0 and type(m['deals']) is int and m['deals']>0,'Bad deal range')
        require(isinstance(m['batch'],str) and m['batch'],'Missing batch')
        require(m['first'].get('mode')==m['second'].get('mode') and m['first']['mode'] in ('pure','strict','time'),'Modes must agree')
        span=(m['seed'],m['seed']+m['deals'])
        batch=m['batch']
        require(batch not in ranges or ranges[batch]==span,'Batch range changed across matches')
        ranges[batch]=span
    spans=list(ranges.values())
    require(all(max(a,c)>=min(b,d) for i,(a,b) in enumerate(spans) for c,d in spans[i+1:]),'Independent batches overlap')
    require(isinstance(s.get('files'),dict) and s['files'],'Supply policy/source/model file hashes')
    for name,h in s['files'].items():
        path=ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and path.resolve().is_relative_to(ROOT),'Bad fingerprint path')
        require(isinstance(h,str) and digest(path)==h,'Fingerprint changed '+name)
    return s

def register(out,spec):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with lock(out):
        s=validate(spec)
        plan=dict(spec=s,contest_sha256=digest(__file__),schema='v12-contest-v1',threads=1,start_method='spawn')
        path=out/'protocol.json'
        if path.exists():require(json.loads(path.read_bytes())==plan,'Already registered differently')
        else:
            require(not any(out.glob('*/games.jsonl')),'Cannot register after games')
            save(path,plan)
    return plan

def protocol(out):
    p=json.loads((Path(out)/'protocol.json').read_bytes())
    require(p['contest_sha256']==digest(__file__),'Contest code changed')
    validate(p['spec'])
    return p

def read_records(path,m,repair=False):
    if not path.exists():return []
    data=path.read_bytes();lines=data.splitlines(keepends=True);records=[];offset=0
    for n,line in enumerate(lines):
        if not line.endswith(b'\n'):
            require(repair and n==len(lines)-1,'Incomplete journal line')
            with path.open('r+b') as f:f.truncate(offset)
            break
        record=json.loads(line)
        games=record['games']
        require(len(games)==2 and [g['seat'] for g in games]==[0,1] and all(g['seed']==m['seed']+n for g in games),'Changed deal sequence')
        require(isinstance(record['counts'],list) and len(record['counts'])==2,'Missing counters')
        for x in record['counts']:
            require(all(isinstance(k,str) and type(v) is int and v>=0 for k,v in x.items()),'Invalid stored counters')
        records.append(record);offset+=len(line)
    require(len(records)<=m['deals'],'Extra deals')
    return records

def summarize(folder,m):
    records=read_records(folder/'games.jsonl',m)
    require(len(records)==m['deals'],'Incomplete contest')
    pairs=[r['games'] for r in records]
    audit=verify(pairs);result=stats(pairs)
    totals=[Counter(rollouts=0,searches=0),Counter(rollouts=0,searches=0)]
    for r in records:
        for c,x in zip(totals,r['counts']):c.update(x)
    result.update(replay=audit,counts=[dict(c) for c in totals],match=m,
                  games_sha256=digest(folder/'games.jsonl'))
    return result

def replay(out):
    out=Path(out);p=protocol(out);result={}
    for m in p['spec']['matches']:
        result[m['name']]=summarize(out/m['name'],m)
    return dict(purpose=p['spec']['purpose'],matches=result,passed=all(r['passed'] for r in result.values()),
                protocol_sha256=digest(out/'protocol.json'))

def run(out,workers=1):
    require(type(workers) is int and workers>=1,'Positive workers required')
    out=Path(out)
    with lock(out):
        p=protocol(out);results={}
        for m in p['spec']['matches']:
            folder=out/m['name'];folder.mkdir(exist_ok=True)
            path=folder/'games.jsonl';records=read_records(path,m,repair=True)
            jobs=range(m['seed']+len(records),m['seed']+m['deals'])
            def append(items):
                with path.open('a') as f:
                    for k,row in enumerate(items,1):
                        f.write(json.dumps(row,separators=(',',':'))+'\n')
                        if k%32==0:f.flush();os.fsync(f.fileno())
                    f.flush();os.fsync(f.fileno())
            if len(records)<m['deals']:
                if workers==1:
                    _init(m['first'],m['second']);append(map(_pair,jobs))
                else:
                    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=_init,
                                             initargs=(m['first'],m['second'])) as pool:
                        append(pool.map(_pair,jobs,chunksize=8))
            protocol(out)
            result=summarize(folder,m)
            old=folder/'summary.json'
            if old.exists():require(json.loads(old.read_bytes())==result,'Saved summary differs')
            else:save(old,result)
            results[m['name']]=result
        result=dict(purpose=p['spec']['purpose'],matches=results,passed=all(r['passed'] for r in results.values()),
                    protocol_sha256=digest(out/'protocol.json'))
        save(out/'summary.json',result)
        return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='op',required=True)
    a=sub.add_parser('register');a.add_argument('out',type=Path);a.add_argument('--spec',type=Path,required=True)
    a=sub.add_parser('run');a.add_argument('out',type=Path);a.add_argument('--workers',type=int,default=1)
    a=sub.add_parser('replay');a.add_argument('out',type=Path)
    args=ap.parse_args()
    result=register(args.out,json.loads(args.spec.read_bytes())) if args.op=='register' else run(args.out,args.workers) if args.op=='run' else replay(args.out)
    print(json.dumps(result,indent=2,allow_nan=False))
