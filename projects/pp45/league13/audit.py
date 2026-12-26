"""Save the two frozen policies on unseen public games before inspecting the challenger."""
from .trees import *
from v13.compact import Specialist
from v12.deep import choose as deep
from functools import lru_cache
@lru_cache
def base():return Specialist()
def prepare(args):
    name,key=args;dest=D/name/str(key)
    if dest.with_suffix('.npz').exists():return key
    g=Game(prefix(key))
    a={}
    for n,fn in [('deep',deep),('specialist',base())]:
        for p,pl in enumerate(g.players):a[n+str(p)]=pl.policy(fn).astype('i1')
    np.savez_compressed(dest,**a,idx=g.idx.astype('i4'),mass=g.weight)
    return key,g.count,g.weight
if __name__=='__main__':
    for nm,start,count in [('cal',752000001,16),('test',753000001,48)]:
        (D/nm).mkdir(exist_ok=True)
        plan=seeds(start,count)
        write(D/(nm+'.json'),plan)
        with ProcessPoolExecutor(7) as ex:
            for z in ex.map(prepare,[(nm,k) for k in plan]):print(z,flush=True)
