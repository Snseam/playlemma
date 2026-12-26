"""Fit relative counterfactual value targets with a frozen-policy anchor."""
from .improve import BASE, CACHE, FMT, OUT
from .fit import SHAPE, export, forward
from hashlib import sha256
import json
import numpy as np


def restore(path):
    raw=np.fromfile(path,"<f4")
    params=[]
    for a,b in zip(SHAPE,SHAPE[1:]):
        params.extend([raw[:a*b].reshape(a,b),raw[a*b:a*b+b]])
        raw=raw[(a+1)*b:]
    if raw.size:raise ValueError("extra weights")
    return params


def offsets(rows):
    starts=[]
    i=0
    while i<len(rows):
        starts.append(i)
        n=int(rows[i,0])
        if n<2 or not np.all(rows[i:i+n,0]==n):
            raise ValueError("corrupt group")
        i+=n
    if i!=len(rows):raise ValueError("short row")
    return np.array(starts,dtype='i')


def center(v,starts,counts):
    return v-np.repeat(np.add.reduceat(v,starts)/counts,counts)


def evaluate(rows,params):
    starts=offsets(rows)
    counts=rows[starts,0].astype('i')
    scores=rows[:,2]+4*rows[:,3]
    pred=forward(rows[:,5:],params)[-1].ravel()
    selected=[i+pred[i:i+n].argmax() for i,n in zip(starts,counts)]
    best=np.maximum.reduceat(scores,starts)
    effort=best-scores[selected]
    centered=center(pred-scores/22.5,starts,counts)
    return dict(n=len(starts),regret=float(effort.mean()),match=float((effort==0).mean()),
                value=float(rows[selected,2].mean()),win_rate=float(((1+rows[selected,3])*.5).mean()),
                centered_mse=float((np.add.reduceat(centered**2,starts)/counts).mean()))


def train():
    raw=json.loads((OUT/"improvement.json").read_text())
    if sha256((OUT/BASE).read_bytes()).hexdigest()!=raw["baseline_sha256"]:raise ValueError("baseline")
    data=CACHE/"improvement.bin"
    if sha256(data.read_bytes()).hexdigest()!=raw["sha256"]:raise ValueError("data")
    all_rows=np.fromfile(data,'f').reshape(-1,FMT)
    rows,test=np.split(all_rows,[raw['split_row']])
    starts=offsets(rows)
    rng=np.random.default_rng(27793)
    params=restore(OUT/BASE)
    mom=[np.zeros_like(p) for p in params]
    sq=[np.zeros_like(p) for p in params]
    report=dict(groups=len(starts),rows=len(rows),validation_rows=len(test),baseline=BASE,
                seed=27793,target="(mean_net + 4 * mean_sign) / 22.5",anchor=.32,
                initial=evaluate(test,params),curve=[])
    step=0
    batch=192
    for epoch,lr in enumerate([.00013,.00009,.00006,.00004,.00002],1):
        for begin in rng.permutation(np.arange(0,len(starts),batch)):
            stop=min(len(starts),begin+batch)
            first=starts[begin]
            piece=rows[first:starts[stop] if stop<len(starts) else len(rows)]
            ix=starts[begin:stop]-first
            counts=piece[ix,0].astype('i')
            x=piece[:,5:]
            inp=forward(x,params)
            p=inp[-1].ravel()
            relative=center(p-(piece[:,2]+4*piece[:,3])/22.5,ix,counts)
            g=relative+.32*(p-piece[:,1])
            weights=(1+.40*x[:,381]+.35*(piece[:,4]>=9))
            g=(g*weights/np.repeat(counts,counts)/len(ix)).astype('f')[:,None]
            step+=1
            for i in range(len(params)-2,-1,-2):
                dx=g@params[i].T if i else None
                for j,d in enumerate([inp[i//2].T@g,g.sum(0)],i):
                    mom[j]*=.9;mom[j]+=.1*d
                    sq[j]*=.999;sq[j]+=.001*d*d
                    params[j]-=lr*np.sqrt(1-.999**step)/(1-.9**step)*mom[j]/(np.sqrt(sq[j])+1e-8)
                if i:g=dx*(inp[i//2]>0)
        file=OUT/f"v6-{epoch}.bin"
        row=dict(epoch=epoch,lr=lr,file=file.name,sha256=export(params,file),**evaluate(test,params))
        report["curve"].append(row)
        (OUT/"refine.json").write_text(json.dumps(report,indent=2)+"\n")
        print(row,flush=True)


if __name__=="__main__":
    train()
