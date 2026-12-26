from .trees import D,digest,write,np
from v13.evidence import read
from shutil import copyfile
def check(folder):
    r=read(folder/'gpu.json')
    assert r['gpu']=='Tesla T4' and r['source']==digest(D.parent/'league13/gpu_train.py')
    assert r['inputs']==read(D/'source.json')['inputs']=={p.name:digest(p) for p in sorted((D/'pack').glob('*.npz'))}
    files=['gpu.json','gpu.log','gpu.csv']
    assert (folder/'gpu.log').read_text().strip().endswith('FINISHED')
    assert set(r['runs'])=={'safe','guard','pool'}
    for tag,q in r['runs'].items():
        files.append(tag+'.npz')
        assert digest(folder/files[-1])==q['sha']
        with np.load(folder/files[-1],allow_pickle=False) as z:
            assert all(np.isfinite(x).all() for x in z.values())
    samples=np.loadtxt(folder/'gpu.csv',delimiter=',',usecols=(1,2,3))
    stats=dict(n=len(samples),mean=float(samples[:,0].mean()),zero=float((samples[:,0]==0).mean()),power=float(samples[:,2].mean()),peak=float(samples[:,1].max()),seconds=r['seconds'])
    return dict(files={k:digest(folder/k) for k in files},stats=stats)
if __name__=='__main__':
    tmp=D/'tmp/current'
    audit=check(tmp)
    for k,h in audit['files'].items():
        assert not (D/k).exists() or digest(D/k)==h
        copyfile(tmp/k,D/k)
    assert check(D)==audit
    print(audit);write(D/'receipt.json',audit)
