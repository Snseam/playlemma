"""New development deals. Adaptive vs the same Adaptive plus the refitted model."""
from . import matches as m
from league13.adaptive import Adaptive
from concurrent.futures import ProcessPoolExecutor
from .matches import OUT,read,write,digest,np,json,ROOT
def init():
    m.init()
    m.actors['league']=Adaptive('safe')
    m.actors['extra'].coef=np.asarray(read(OUT/'robust.json')['weights'])
if __name__=='__main__':
    k=757052001
    n=1024
    plan=dict(start=k,n=n,control='Adaptive(safe)',variant='Adaptive plus robust when own > 3 versus 2/3',
              sha={str(p.relative_to(ROOT)):digest(p) for p in [OUT/'robust.json',OUT/'adapt.py',OUT/'matches.py',ROOT/'league13/adaptive.py',ROOT/'league13_data/safe.npz']})
    with (OUT/'adaptive-plan.json').open('x') as f:json.dump(plan,f,indent=2)
    rows=[]
    with ProcessPoolExecutor(2,initializer=init) as pool,(OUT/'adaptive.jsonl').open('x') as f:
        for r in pool.map(m.batch,range(k,k+n,4)):
            rows.extend(r)
            for row in r:f.write(json.dumps(row,separators=(',',':'))+'\n')
            if len(rows)%64==0:print(len(rows),flush=True);f.flush()
    assert len(rows)==n
    result=m.score(rows)
    write(OUT/'adaptive-scores.json',result)
    for key,v in result.items():print(key,v['win']['mean'],v['net']['mean'],v['net']['ci95'])
