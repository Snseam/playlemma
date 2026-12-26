"""Check and account for every T4 artifact before removing a job directory."""
from .evidence import *
import gzip
def audit():
    r=read(D/'label/run.json');f=read(D/'fast/report.json')
    assert r['done'] and f['done'] and r['input']==f['input']==digest(D/'traces.gz')
    assert r['source']==digest(ROOT/'v13/label.py') and f['source']==digest(ROOT/'v13/distill.py')
    assert f['sha']==digest(D/'fast/best.npz')
    assert len(r['batches'])==24 and len({b['hash'] for b in r['bench']})==1
    n=0;groups=0;worlds=0
    for i,b in enumerate(r['batches']):
        p=D/'label'/b['name'];assert digest(p)==b['sha']
        with np.load(p,allow_pickle=False) as a:
            q=a['q'];z=a['z']
            assert sha256(q.tobytes()+z.tobytes()).hexdigest()==b['hash']
            assert len(q)==len(z)==b['groups'] and z.shape[1:]==(6,129,2)
            assert np.all((q[:,0]<716170001)==(i<16))
            valid=np.arange(6)<q[:,5:6]
            assert (np.abs(z[valid][:,:,1])==1).all() and not z[~valid].any()
            assert valid.sum()*129==b['rollouts']
            worlds+=int(valid.sum());groups+=len(q);n+=b['rollouts']
    sources={path:sig for p in D.glob('received-*.json') for path,sig in read(p)['files'].items()}
    assert len(sources)==31 and all(digest(ROOT/p)==v for p,v in sources.items())
    a=np.loadtxt(D/'label/samples.csv',delimiter=',',usecols=(1,2,3))
    out=dict(artifacts=len(sources),rollouts=n,public_rollouts=worlds*128,training_only_truth=worlds,groups=groups,
        total_s=r['total_s'],rollouts_per_second=n/r['total_s'],telemetry=len(a),utilization=float(a[:,0].mean()),
        zero=float(np.mean(a[:,0]==0)),peak_MiB=int(a[:,1].max()),power_W=float(a[:,2].mean()),
        selected=r['selected'],fast_epoch=f['epoch'],nll_before=f['curve'][0][1],nll_after=f['best'])
    return out
if __name__=='__main__':
    out=audit();write(D/'resources.json',out);print(out)
