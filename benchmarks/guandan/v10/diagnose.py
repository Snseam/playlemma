"""Forecast quality on new four-style matches with privileged labels only."""
import json
import numpy as np

from benchmarks.guandan.v10.test_player import forward
from research.guandan.v10.build import BENCH, digest
from research.guandan.v10.data import load

def metric(pred,y):
    prior=np.bincount(y,minlength=pred.shape[1])/len(y)
    nll=lambda p:float(-np.log(np.clip(p,1.e-10,1)).mean())
    result=dict(nll=nll(pred[np.arange(len(y)),y]),constant_nll=nll(prior[y]),
                top1=float(np.mean(pred.argmax(1)==y)),constant_top1=float(prior.max()))
    if pred.shape[1]==8:
        bits=(np.arange(8)[:,None]>>np.arange(3))&1
        marginal=pred@bits
        observed=np.where(bits[y],marginal,1-marginal)
        result['independent_nll']=nll(observed.prod(1))
        mate=marginal[:,1];truth=bits[y,1]
    else:
        mate=pred[:,2];truth=y==2
    result.update(mate_brier=float(((mate-truth)**2).mean()),
                  mate_constant_brier=float(np.var(truth.astype('f8'))))
    return result

def diagnose():
    x,labels,meta=load('diagnostic')
    y=labels.reshape(-1,7)
    preds=[]
    for name in ('one','two'):
        weights=np.fromfile(BENCH/name/'network.bin','<f4')
        preds.append(forward(x.reshape(-1,432).astype('f'),weights))
    average=np.mean(preds,axis=0)
    heads=np.split(average,[8,16,24,28,32],axis=1)
    names=['regular','bomb','out','next_control','first']
    metrics={k:metric(heads[i],y[:,i]) for i,k in enumerate(names)}
    record=dict(dataset=meta,targets=len(y),metrics=metrics,
                weights=[digest(BENCH/name/'network.bin') for name in ('one','two')])
    print(json.dumps(metrics,indent=2))
    path=BENCH/'forecast.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['dataset']['sha256']!=meta['sha256']:raise ValueError('data mismatch')
        for key,summary in metrics.items():
            for measure,score in summary.items():
                if abs(score-old['metrics'][key][measure])>1e-5:raise ValueError(key)
    else:
        with path.open('x') as f:
            json.dump(record,f,indent=2)
            f.write('\n')

if __name__=='__main__':
    diagnose()
