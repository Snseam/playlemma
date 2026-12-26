"""Build disjoint public continuation games. Only the referee enumerates paired hands."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from side_v13.endgame import Game, prefix
from v12.search import make
from v12.player import choose
from pp45.engine import show
from pp45.player import label
from time import monotonic
from v13.evidence import write,digest,np
import sys
D=Path(__file__).resolve().parents[1]/'league13_data'
def seeds(start,n):
    found=[]
    for i in range(start,start+10000):
        h=prefix(i)
        if h:found.append(i)
        if len(found)==n:return found
    raise ValueError('not enough')
def build(key):
    seed,folder=key
    dest=D/folder/f'{seed}.npz'
    if dest.exists():return seed,digest(dest)
    t=monotonic()
    g=Game(prefix(seed))
    old=make(dict(model='V11',mode='pure'))
    def strict(v):return choose(v,'strict')
    data={'idx':g.idx.astype('i4'),'pay':g.values.astype('i4'),'mass':g.weight}
    for p,pl in enumerate(g.players):
        data[f'league{p}']=np.stack([pl.policy(fn) for fn in [old,choose,strict]]).astype('i1')
        for k,(par,act) in enumerate(pl.layers):
            data[f'L{p}_{k}']=np.column_stack((par,act)).astype('i4')
    np.savez_compressed(dest,**data)
    return seed,digest(dest),g.count,g.weight,sum(len(p.info) for p in g.players),round(monotonic()-t,2)
if __name__=='__main__':
    folder,start,n,workers=sys.argv[1:]
    ps=seeds(int(start),int(n));(D/folder).mkdir(exist_ok=True)
    print(ps,flush=True)
    with ProcessPoolExecutor(int(workers)) as ex:
        for x in ex.map(build,[(s,folder) for s in ps]):print(x,flush=True)
