from .audit import *
from .adaptive import Adaptive,League
from v13.evidence import read
from .stats import metric
@lru_cache
def policies():return {'deep':deep,'specialist':base(),'adaptive':Adaptive(),'safe':League()}
def run(seed):
    g=Game(prefix(seed));out={}
    for name,fn in policies().items():
        x=[pl.policy(fn) for pl in g.players]
        out[name]=[g.audit(x,0)['nashconv']/2,g.audit(x,1)['nashconv']*25]
    return dict(seed=seed,value=out)
if __name__=='__main__':
    seeds=read(D/'followup.json')['prefixes']
    with ProcessPoolExecutor(3) as pool:items=list(pool.map(run,seeds))
    a={k:np.array([i['value'][k] for i in items]) for k in items[0]['value']}
    out=dict(rows=items,means={k:v.mean(0).tolist() for k,v in a.items()},delta={})
    for k in ['safe','specialist','deep']:
        out['delta'][k]=[metric(x,draws=30000) for x in (a['adaptive']-a[k]).T]
    write(D/'new-local.json',out);print(out['means'])
