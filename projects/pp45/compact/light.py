"""Independent student, initialized from random Gaussian weights.
Data contain public states, candidate actions and frozen teacher output labels.
The training loop never reads teacher weights.
"""
import argparse
import ctypes as C
from pathlib import Path
import json
import time
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parent/"challenge"/"cache"
OUT=ROOT.parent/"compact_data"
SHAPE=(384,64,32,16,1)
def samples(name):
    src=CACHE/(name+".bin")
    capacity=src.stat().st_size//96+1
    lib=C.CDLL(str(CACHE/"reader.so"))
    read=lib.readgroups
    read.argtypes=[C.c_char_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
    read.restype=C.c_int
    x=np.zeros((capacity,384),'f')
    y=np.empty(capacity,'f')
    sizes=np.empty(capacity,'i')
    n=read(bytes(src),x.ctypes.data,y.ctypes.data,sizes.ctypes.data,capacity)
    if n<=0:raise ValueError((src,n))
    sizes=sizes[:n]
    end=int(sizes.sum())
    if not end*96+n*2==src.stat().st_size:raise ValueError("training records")
    return x[:end],y[:end,None],sizes


def forward(x,params):
    v=[x]
    for i in range(0,len(params),2):
        z=v[-1]@params[i]+params[i+1]
        if i!=len(params)-2:np.maximum(z,0,out=z)
        v.append(z)
    return v


def evaluate(test,params):
    x,y,ns=test
    pred=np.concatenate([forward(chunk,params)[-1] for chunk in np.array_split(x,20)]).ravel()
    y=y.ravel()
    offsets=np.cumsum(ns)-ns
    chosen=[a+np.argmax(pred[a:a+n]) for a,n in zip(offsets,ns)]
    mx=np.maximum.reduceat(y,offsets)
    regret=mx-y[chosen]
    return dict(groups=len(ns),mse=float(np.mean((y-pred)**2)),optimal=float(np.mean(regret<1e-6)),
                regret=float(np.mean(regret)),top5=float(np.mean(
                    np.add.reduceat((pred>np.repeat(pred[offsets],ns)).astype('i'),offsets)<5)))


def export(params,path):
    blob=b"".join(p.astype("<f4").tobytes() for p in params)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return hashlib.sha256(blob).hexdigest()


def fit(epochs,shards,tag):
    start=time.monotonic()
    test=samples("smoke")
    rng=np.random.default_rng(773081)
    params=[]
    for i,j in zip(SHAPE,SHAPE[1:]):
        params.extend([rng.normal(0,np.sqrt(1.7/i),(i,j)).astype('f'),np.zeros(j,'f')])
    mom=[np.zeros_like(p) for p in params]
    sq=[np.zeros_like(p) for p in params]
    report=dict(architecture=SHAPE,initialization="random 773081",training_seeds=[23019+i for i in range(shards)],
                validation_seed=1201,deals_per_shard=25000,source="frozen offline teacher output labels only",
                validation_deals=1000,validation_groups=len(test[2]),curve=[],shards={})
    step=0
    for epoch in range(epochs):
        lr=[.0015,.001,.0007,.0005,.00035,.00025,.00016,.0001,.00007,.00005][min(epoch,9)]
        for file in rng.permutation(shards):
            x,y,ns=samples("data"+str(file))
            report["shards"][str(file)]=[int(len(ns)),len(y)]
            offsets=np.cumsum(ns)-ns
            batch=480
            for beg in rng.permutation(np.arange(0,len(ns),batch)):
                first=offsets[beg]
                nxt=min(len(ns),beg+batch)
                last=offsets[nxt] if nxt<len(ns) else len(x)
                count=ns[beg:nxt]
                starts=offsets[beg:nxt]-first
                inputs=forward(x[first:last],params)
                diff=inputs[-1].ravel()-y[first:last,0]
                centered=diff-np.repeat(np.add.reduceat(diff,starts)/count,count)
                # Position-balanced squared error plus relative preference loss.
                lead=x[first:last,381]
                early=x[first:last,240+9:240+16].sum(1)
                g=((diff+2*centered)*(1+.32*lead+.30*early)/np.repeat(count,count)/len(count)).astype('f')[:,None]
                step+=1
                for i in range(len(params)-2,-1,-2):
                    dx=g@params[i].T if i else None
                    grads=(inputs[i//2].T@g,g.sum(0))
                    for j,d in enumerate(grads,i):
                        mom[j]*=.9;mom[j]+=.1*d
                        sq[j]*=.999;sq[j]+=.001*d*d
                        params[j]-=lr*np.sqrt(1-.999**step)/(1-.9**step)*mom[j]/(np.sqrt(sq[j])+1e-8)
                    if i:g=dx*(inputs[i//2]>0)
            del x,y
            print(epoch+1,file,"time",round(time.monotonic()-start,2),flush=True)
        file=OUT/f"{tag}-{epoch+1}.bin"
        row=dict(epoch=epoch+1,lr=lr,**evaluate(test,params),file=file.name,sha256=export(params,file))
        report["curve"].append(row)
        (OUT/f"{tag}.json").write_text(json.dumps(report,indent=2)+"\n")
        print(row,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs",type=int,default=8)
    ap.add_argument("--shards",type=int,default=5)
    ap.add_argument("--tag",default="light")
    args=ap.parse_args()
    fit(args.epochs,args.shards,args.tag)
