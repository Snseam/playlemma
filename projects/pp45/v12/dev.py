from . import contest as cc
from .policy import make
from .contest import ROOT,save,digest
from pathlib import Path
import json,sys,time,random,statistics
from v10 import measure
from compute.timing import decode
from challenge.stats import _summary,verify
D=ROOT/'v12_data'
def cfg(name='r0/e5',mode='time',**more):
    path='v12_data/league/'+name+'.bin'
    return dict(model='V12',mode=mode,root=path,sha256=digest(ROOT/path),**more)
def clock(cases,seed,n,out,opps=('V11','K48')):
    suite={**cases,**{op:dict(model=op,mode='time') for op in opps}}
    loaded={k:make(a) for k,a in suite.items()}
    for r in measure.corpus(706800001,3,0)['positions']:
        for f in loaded.values():measure._call(f,decode(r['view']))
    rows=[];rng=random.Random(9917)
    for r in measure.corpus(seed,n,0)['positions']:
        v=decode(r['view']);order=list(loaded);rng.shuffle(order)
        rows.append(dict(seed=r['seed'],ply=r['ply'],order=order,results={k:measure._call(loaded[k],v) for k in order}))
    met={k:measure._summary(rows,k,20.) for k in suite}
    for k,x in met.items():print(k,*[round(x[c]['mean_ms'],4) for c in ('thread_cpu_ms','wall_ms')],flush=True)
    save(D/out,dict(seed=seed,per_stratum=n,config=suite,summary=met,rows=rows))
    return met
def play(name,a,op,start,n,workers=8):
    folder=D/'dev'/name;folder.mkdir(parents=True,exist_ok=False)
    b=dict(model=op,mode=a['mode'])
    save(folder/'plan.json',dict(a=a,b=b,start=start,n=n,source=digest(ROOT/'v12/policy.py')))
    t=time.monotonic()
    with cc.ProcessPoolExecutor(workers,mp_context=cc.multiprocessing.get_context('spawn'),initializer=cc._init,initargs=(a,b)) as pool,(folder/'games.jsonl').open('w') as f:
        pairs=[]
        for x in pool.map(cc._pair,range(start,start+n),chunksize=8):
            pairs.append(x['games']);f.write(json.dumps(x,separators=(',',':'))+'\n')
    result=_summary(pairs,draws=5000,seed=1134)
    result.update(audit=verify(pairs),elapsed=time.monotonic()-t)
    save(folder/'result.json',result)
    print(name,result['win_rate'],result['net'],round(result['elapsed'],2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='first':
        clock(dict(early=cfg(),mid=cfg(worlds=29,late_n=96),late=cfg(worlds=32,late_n=88,threshold=10,blend=.5)),706000001,60,'timing1.json')
        for mode in ['pure','strict','time']:
            play('rl-'+mode,cfg(mode=mode),'V11',707000001,2048)
    else:
        for x in json.loads(Path(sys.argv[1]).read_text()):play(**x)
