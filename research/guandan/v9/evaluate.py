"""Offline development comparison of fixed feed-forward scoring heads."""
import json
import numpy as np
import torch as th
from .build import BENCH, BASE, digest
from .train import Dataset, WIDTHS, CONFIGS, decisions, pack

def predict(run,x):
    directory=BENCH/run
    chosen=json.loads((directory/'selected.json').read_text())
    path=directory/f"net-{chosen['epoch']}.bin"
    if digest(path)!=chosen['weights']:
        raise ValueError('invalid student')
    weights=th.from_numpy(np.fromfile(path,dtype='<f4'))
    cursor=0
    for a,b in zip(WIDTHS,WIDTHS[1:]):
        end=cursor+a*b
        x=x@weights[cursor:end].reshape(a,b)+weights[end:end+b]
        if b!=3:x=th.nn.functional.silu(x)
        cursor=end+b
    assert cursor==len(weights)
    return x

def evaluate():
    th.set_num_threads(1)
    data=Dataset(['valid'])
    x,y,mask=data.batch(slice(None))
    labels=pack(y[:,:3],mask)
    streams=[decisions(predict(name,x),y) for name in ('s1','s2')]
    answer={}
    for name,cols in zip(('s1','s2','mean'),[*streams,sum(streams)/2]):
        output=[]
        for j,w in enumerate(CONFIGS):
            p=pack((cols@th.tensor(w,dtype=cols.dtype))[:,None],mask).squeeze(-1)
            act=p.masked_fill(~mask,-1e6).argmax(1)
            actual=labels[th.arange(data.n),act]
            delta=actual-labels[:,0]
            net,win=delta[:,:2].mean(0).tolist()
            output.append(dict(config=j,change=float((act>0).float().mean()),
                               net=net,win=win,utility=net+2*win,
                               agreement=float(actual[:,2].mean())))
        answer[name]=output
        best=max(output,key=lambda e:e['utility'])
        print(name,'highest expected advantage',best,flush=True)
    with (BENCH/'dev-validation.json').open('x') as f:
        json.dump(dict(source=digest(BASE/'evaluate.py'),
                       seed=data.meta['valid']['seed'],records=data.n,results=answer),f,indent=2)
        f.write('\n')

if __name__=='__main__':
    evaluate()
