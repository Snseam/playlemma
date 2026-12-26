"""Train a regret-weighted historical opponent model. Freeze before fresh 75708* tests."""
from .fit import load,loss,fit,write,compare,read,OUT,D,NAMES,digest,np
from .history import chunks,generate
from concurrent.futures import ProcessPoolExecutor
def train(files):
    seed,style,k,x=(np.concatenate(t) for t in zip(*(load(f) for f in files)))
    keep=seed%10!=0
    ref=np.array(read(OUT/'fixed.json')['weights'])
    labels=2*style+k-2
    groups=[np.flatnonzero((labels==i)&keep) for i in range(10)]
    # Group DRO on excess prediction loss over the previous hand model.
    rng=np.random.default_rng(415)
    priors=np.array([.25,.15,.10,.10,.40])
    priors=np.repeat(priors/2,2)
    prices=priors.copy();models=[];curve=[]
    for it in range(5):
        p=.3*priors+.7*prices
        train=np.concatenate([np.resize(rng.permutation(g),round(m*18000)) for g,m in zip(groups,p)])
        idx=np.concatenate([train,np.flatnonzero(~keep)])
        candidate=fit(x[idx],keep[idx])
        beta=np.array(candidate['parameters']);models.append(beta)
        excess=loss(x@beta)-loss(x@ref)
        excess_mean=np.array([excess[g].mean() for g in groups])
        prices*=np.exp(10*excess_mean);prices/=prices.sum()
        curve.append(dict(iteration=it+1,group_weights=p.tolist(),fit_excess=excess_mean.tolist()))
    model=dict(weights=np.mean(models,axis=0).tolist(),curve=curve,styles=NAMES,counts=np.bincount(style).tolist(),
               datasets={f:digest(OUT/(f+'.npz')) for f in files},fit=int(keep.sum()),valid=int((~keep).sum()),
               evaluation='fresh 757080001..757081024 deep, 757090001..757091024 strict vs pure observer')
    write(OUT/'robust.json',model)
    print('trained',model['counts'],model['fit'],flush=True)
def assess():
    beta=np.array(read(OUT/'robust.json')['weights']);ref=np.array(read(OUT/'fixed.json')['weights'])
    report={}
    with ProcessPoolExecutor(2) as pool:
        for mode,start in [(0,757080001),(4,757090001)]:
            name='eval'+str(mode)
            generate(pool,name,chunks(mode,range(start,start+1024),4))
            seed,style,k,x=load(name)
            assert np.all((seed-start)//1024==0) and (style==mode).all()
            delta=loss(x@beta)-loss(x@ref)
            keys,j=np.unique(seed,return_inverse=True)
            sums=np.bincount(j,weights=delta-delta.mean())
            se=np.std(sums,ddof=1)*np.sqrt(len(keys))/len(delta)
            report[NAMES[mode]]=dict(vs_original=compare(seed,x,beta),fixed=compare(seed,x,ref),
                vs_fixed=dict(delta=float(delta.mean()),ci95=[float(delta.mean()+a*se) for a in [-1.96,1.96]]))
            print(report[NAMES[mode]],flush=True)
    write(OUT/'evaluation.json',report)
if __name__=='__main__':
    import sys
    assert not (OUT/'robust.json').exists()
    train(['old','train2','train3','train4']+sys.argv[1:])
    assess()
