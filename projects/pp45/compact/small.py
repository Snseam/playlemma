"""V8 listwise distillation and regression on shared-world search outcomes."""
from .generate import WIDTH as FMT,OUT,CACHE,PREVIOUS
from challenge.fit import export,forward
from challenge.refine import offsets,center
from hashlib import sha256
import json
import numpy as np
BASE="light-8.bin"


def restore(path):
    a=np.fromfile(path,'f')
    params=[]
    for i,j in ((384,64),(64,32),(32,16),(16,1)):
        params.extend([a[:i*j].reshape(i,j),a[i*j:(i+1)*j]])
        a=a[(i+1)*j:]
    if len(a):raise ValueError("model")
    return params


def softmax(y,ix,n,t):
    z=np.exp((y-np.repeat(np.maximum.reduceat(y,ix),n))/t)
    return z/np.repeat(np.add.reduceat(z,ix),n)


def evaluate(rows,params):
    starts=offsets(rows)
    counts=rows[starts,0].astype('i')
    scores=rows[:,2]+3*rows[:,3]
    pred=forward(rows[:,7:],params)[-1].ravel()
    selected=[i+pred[i:i+n].argmax() for i,n in zip(starts,counts)]
    best=np.maximum.reduceat(scores,starts)
    effort=best-scores[selected]
    centered=center(pred-scores/21.,starts,counts)
    return dict(n=len(starts),regret=float(effort.mean()),match=float((effort==0).mean()),
                value=float(rows[selected,2].mean()),win_rate=float(((1+rows[selected,3])*.5).mean()),
                centered_mse=float((np.add.reduceat(centered**2,starts)/counts).mean()))


def train():
    raw=json.loads((OUT/"generate.json").read_text())
    if sha256((OUT/BASE).read_bytes()).hexdigest()!=json.loads((OUT/"light.json").read_text())["curve"][-1]["sha256"]:raise ValueError("baseline")
    data=CACHE/"search.bin"
    if sha256(data.read_bytes()).hexdigest()!=raw["sha256"]:raise ValueError("data")
    all_rows=np.fromfile(data,'f').reshape(-1,FMT)
    rows,test=np.split(all_rows,[raw['split_row']])
    starts=offsets(rows)
    rng=np.random.default_rng(974215)
    params=restore(OUT/BASE)
    mom=[np.zeros_like(p) for p in params]
    sq=[np.zeros_like(p) for p in params]
    report=dict(groups=len(starts),rows=len(rows),validation_rows=len(test),baseline=BASE,
                seed=974215,target="(mean_net + 3 * mean_sign) / 21",anchor=.09,
                initial=evaluate(test,params),curve=[])
    step=0
    batch=192
    for epoch,lr in enumerate([.00019,.00014,.0001,.00008,.00006,.000045,.00003,.000015],1):
        for begin in rng.permutation(np.arange(0,len(starts),batch)):
            stop=min(len(starts),begin+batch)
            first=starts[begin]
            piece=rows[first:starts[stop] if stop<len(starts) else len(rows)]
            ix=starts[begin:stop]-first
            counts=piece[ix,0].astype('i')
            x=piece[:,7:]
            inp=forward(x,params)
            p=inp[-1].ravel()
            target=(piece[:,2]+3*piece[:,3])/21.
            surprise=np.maximum.reduceat(target,ix)-target[ix]
            scale=(1+np.minimum(1.,surprise*4)+.32*(piece[ix,4]>=9)+
                   .38*x[ix,381]*piece[ix,5]+.30*x[ix,161:164].sum(1))
            distill=softmax(p,ix,counts,.075)-softmax(target,ix,counts,.075)
            d=center(p-target,ix,counts)+.09*(p-piece[:,1])
            g=(np.repeat(scale,counts)*(d/np.repeat(counts,counts)+.045*distill)/len(ix)).astype("f")[:,None]
            step+=1
            for i in range(len(params)-2,-1,-2):
                dx=g@params[i].T if i else None
                for j,d in enumerate([inp[i//2].T@g,g.sum(0)],i):
                    mom[j]*=.9;mom[j]+=.1*d
                    sq[j]*=.999;sq[j]+=.001*d*d
                    params[j]-=lr*np.sqrt(1-.999**step)/(1-.9**step)*mom[j]/(np.sqrt(sq[j])+1e-8)
                if i:g=dx*(inp[i//2]>0)
        file=OUT/f"small-{epoch}.bin"
        row=dict(epoch=epoch,lr=lr,file=file.name,sha256=export(params,file),**evaluate(test,params))
        report["curve"].append(row)
        report["selected"]=min(report["curve"],key=lambda z:z["regret"])
        (OUT/"small.json").write_text(json.dumps(report,indent=2)+"\n")
        print(row,flush=True)


if __name__=="__main__":
    train()
