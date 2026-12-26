from .trees import *
from .encode import features
def one(path):
    g=Game(prefix(int(path.stem)))
    d=dict(np.load(path))
    assert np.array_equal(g.idx,d['idx'])
    for p,pl in enumerate(g.players):
        rows=[];sx=[];layers=[]
        for v,(parent,ids) in pl.info.items():
            rows.append([parent,*ids,*([-1]*(3-len(ids)))])
            sx.append(features(v))
            layers.append(pl.depth[ids[0]])
        d[f'x{p}']=np.array(sx,dtype='f2').reshape(-1,3,128)
        d[f'a{p}']=np.array(rows,dtype='i4').reshape(-1,4)
        d[f'd{p}']=np.asarray(layers,dtype='i4')
    dest=D/'pack'/path.name
    np.savez_compressed(dest,**{k:v for k,v in d.items() if not k.startswith('L')})
    return path.name,len(d['idx'][0]),len(d['a0'])+len(d['a1']),digest(dest)
if __name__=='__main__':
    files=sorted((D/'train').glob('*.npz'));assert len(files)==144
    (D/'pack').mkdir(exist_ok=True)
    with ProcessPoolExecutor(7) as ex:
        for z in ex.map(one,files):print(z,flush=True)
