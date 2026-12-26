"""Frozen equal-style hand model. Independent deal-clustered loss on untouched histories."""
from .history import OUT,D,NAMES,digest,read
from v13.train import fit
from v13.evidence import write
import numpy as np
def load(name):
    with np.load(OUT/(name+'.npz'),allow_pickle=False) as data:
        return tuple(data[k] for k in ['seed','style','k','x'])
def loss(score):
    return np.logaddexp.reduce(score,axis=1)-score[:,0]
def compare(seed,x,beta):
    a=x[:,:,:25]@np.asarray(read(D/'weights.json')['late']['parameters'])*.84+.12*x[:,:,25]
    b=x@beta
    d=loss(b)-loss(a)
    keys,j=np.unique(seed,return_inverse=True)
    sums=np.bincount(j,weights=d)
    counts=np.bincount(j)
    se=np.std(sums-counts*d.mean(),ddof=1)*np.sqrt(len(keys))/len(d)
    return dict(rows=len(d),deals=len(keys),before=float(loss(a).mean()),after=float(loss(b).mean()),
                change=float(d.mean()),ci95=[float(d.mean()+c*se) for c in [-1.96,1.96]])
def train():
    files=['old','train2','train3','train4']
    seed,style,k,x=(np.concatenate(t) for t in zip(*(load(f) for f in files)))
    # Do not select models using any holdout. Balance styles by deterministic replication.
    keep=(seed%10!=0)
    rng=np.random.default_rng(113)
    parts=[np.flatnonzero((style==i)&keep) for i in range(5)]
    size=max(map(len,parts))
    sample=np.concatenate([np.resize(rng.permutation(p),size) for p in parts]+[np.flatnonzero(~keep)])
    result=fit(x[sample],keep[sample])
    report=dict(method='equal style conditional softmax, ridge .00035, no hyperparameter selection',
                sources={n:digest(OUT/(n+'.npz')) for n in files},styles=NAMES,counts=np.bincount(style).tolist(),
                fit_unique=int(keep.sum()),reweighted_rows=5*size,weights=result['parameters'],
                test='757000001, 757020001, 757030001, 757040001; each 1024 deals against a fixed V12 pure observer; compare unnormalized logits without uniform floor; negative delta favors new model')
    write(OUT/'fixed.json',report)
    print('fit',report['counts'],report['fit_unique'],flush=True)
def evaluate():
    model=read(OUT/'fixed.json')
    report={}
    for i in [2,3,4,0]:
        seed,style,k,x=load('dev'+str(i))
        assert np.all(style==i) and np.all((seed-757000001-i*10000)//1024==0)
        report[NAMES[i]]={str(n):compare(seed[m],x[m],model['weights']) for n,m in [(2,k==2),(3,k==3),('all',k>0)]}
        print(NAMES[i],report[NAMES[i]]['all'],flush=True)
    write(OUT/'fresh.json',report)
if __name__=='__main__':
    import sys
    if 'test' in sys.argv:evaluate()
    else:train()
