from .confirm import *
def verify(folder):
    r=read(folder/'extra.json')
    assert r['gpu']=='Tesla T4' and r['source']==digest(D.parent/'league13/ablation.py') and r['base']==digest(D.parent/'league13/gpu_train.py')
    files=['extra.csv','extra.json','extra.log']
    assert (folder/'extra.log').read_text().strip().endswith('FINISHED')
    assert len(r['runs'])==9 and len(set(z['effective_samples'] for z in r['runs'].values()))==1
    for k,v in r['runs'].items():
        if 'sha' in v:
            assert digest(folder/(k+'.npz'))==v['sha'];files.append(k+'.npz')
    assert len(files)==6
    a=np.loadtxt(folder/'extra.csv',delimiter=',',usecols=(1,2,3))
    return dict(files={f:digest(folder/f) for f in files},seconds=r['seconds'],gpu=float(a[:,0].mean()),peak=float(a[:,1].max()),samples=len(a),throughput={k:float(np.mean([q['samples_per_s'] for q in r['runs'].values() if q['batch']==k])) for k in [4096,16384,32768]})
if __name__=='__main__':
    folder=D/'tmp/current';out=verify(folder)
    for k,h in out['files'].items():
        assert not (D/k).exists() or digest(D/k)==h
        copyfile(folder/k,D/k)
    assert out==verify(D)
    print(out);write(D/'extra-receipt.json',out)
