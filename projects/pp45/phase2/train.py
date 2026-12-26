"""Fitted policy improvement from full PP45 self-play. NumPy is used only to fit."""
from concurrent.futures import ProcessPoolExecutor
from random import Random
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from time import monotonic
import json
from pp45.arena import save
from pp45.engine import deal, remove, PASS
from pp45.forecast import _rollout, _continue
from .value import DATA, FEATURES, encode, pick


def training_deal(item):
    seed, stage = item
    rng = Random(seed + 6000)
    state = deal(seed)
    style = seed % 2
    rows, targets, groups = [], [], []
    while state.winner is None:
        p = state.turn
        h, other = state.hands[p], state.hands[1-p]
        moves = state.actions()
        if len(moves) == 1:
            chosen = moves[0]
        else:
            # One chance sample of the hidden cards. The continuation is fixed
            # for all alternative actions, never optimized with access to both hands.
            scores = []
            for m in moves:
                rest = remove(h,m.cards)
                if not rest:
                    value = (30 if len(other)==15 else len(other)) + 10*(m.kind=="bomb")
                else:
                    value = -_rollout(other,rest,m,style)
                scores.append(value)
                rows.append(encode(h,len(other),state.target,m))
            avg=sum(scores)/len(scores)
            targets.extend(value-avg for value in scores)
            groups.append(len(moves))
            if rng.random() < .10:
                chosen = rng.choice(moves)
            elif stage == 1:
                chosen = _continue(h,len(other),state.target,style)
            else:
                chosen = pick(h,len(other),state.target,stage-1)
        state = state.play(chosen)
    return rows, targets, groups, state.scores[0]


def simulate(stage, seeds, workers):
    import numpy as np
    x,y,counts,scores=[],[],[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(a,b,c,d) in enumerate(pool.map(training_deal,((s,stage) for s in seeds),chunksize=20),1):
            x.extend(a)
            y.extend(b)
            counts.extend(c)
            scores.append(d)
            if i % 500 == 0:
                print("stage",stage,"deals",i,"actions",len(y),flush=True)
    return np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32),np.asarray(counts),np.asarray(scores)


def train(stage, samples, epochs, val_groups):
    import numpy as np
    x,y,counts,results=samples
    # Validation deals are generated separately and appended by main().
    train_n=len(results)-200
    if train_n<1:
        raise ValueError("Need at least one training deal and 200 held-out deals")
    split=int(np.sum(counts[:-val_groups]))
    xmu=x[:split].mean(0)
    xs=np.maximum(x[:split].std(0),.05)
    x=(x-xmu)/xs
    rng=np.random.default_rng(5687+stage)
    units=24
    params=[rng.normal(0,.10,(x.shape[1],units)).astype('f'),np.zeros(units,'f'),
            rng.normal(0,.12,units).astype('f')]
    mom=[np.zeros_like(p) for p in params]
    sq=[np.zeros_like(p) for p in params]
    it=0
    curve=[]
    best=float('inf')
    chosen=None
    cuts=np.cumsum(counts[-val_groups:])[:-1]
    ys=np.split(y[split:],cuts)
    for epoch in range(epochs):
        order=rng.permutation(split)
        for start in range(0,split,768):
            idx=order[start:start+768]
            xx=x[idx]
            w,b,o=params
            z=np.tanh(xx@w+b)
            err=(z@o-y[idx])/len(idx)
            d=err[:,None]*o*(1-z*z)
            grads=[xx.T@d+0.00025*w,d.sum(0),z.T@err]
            it+=1
            for a,v,s,g in zip(params,mom,sq,grads):
                v*=.9
                v+=.1*g
                s*=.999
                s+=.001*g*g
                a-=.004*(1-.999**it)**.5/(1-.9**it)*v/(np.sqrt(s)+1e-7)
        w,b,o=params
        val=np.tanh(x[split:]@w+b)@o
        mse=float(((val-y[split:])**2).mean())
        gain=np.mean([r[np.argmax(z)] for r,z in zip(ys,np.split(val,cuts),strict=True)])
        curve.append(dict(epoch=epoch+1,mse=mse,selected_minus_uniform=float(gain)))
        if mse<best:
            best=mse
            chosen=epoch+1,[p.copy() for p in params]
    epoch,(w,b,o)=chosen
    net=dict(stage=stage,epoch=epoch,features=FEATURES,bias=(b-(xmu/xs)@w).tolist(),
             hidden=(w/xs[:,None]).T.tolist(),out=o.tolist())
    save(DATA/f"value_{stage}.json",net)
    report=dict(training_deals=train_n, validation_deals=200,
                training_actions=split,training_states=len(counts)-val_groups,
                validation_actions=len(y)-split,validation_states=val_groups,
                holdout_null_mse=float((y[split:]**2).mean()),selected_epoch=epoch,
                selected=curve[epoch-1],curve=curve,
                labels_sha256=sha256(y.tobytes()+counts.tobytes()+results.tobytes()).hexdigest())
    print("selected",stage,report["selected"],"n",split,"states",len(counts)-val_groups,flush=True)
    return report


def main():
    import numpy as np
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--deals",type=int,default=3500)
    ap.add_argument("--epochs",type=int,default=16)
    args=ap.parse_args()
    if not 1<=args.deals<=10000 or min(args.workers,args.epochs)<1:
        ap.error("Need 1..10000 deals and positive workers/epochs")
    start=monotonic()
    for stage in (1,2):
        first=300000+stage*20000
        validation=first+12000
        samples=simulate(stage,range(first,first+args.deals),args.workers)
        val=simulate(stage,range(validation,validation+200),args.workers)
        report=train(stage,tuple(np.concatenate(pair) for pair in zip(samples,val)),args.epochs,len(val[2]))
        report.update(stage=stage,train_first=first,validation_first=validation,
                      numpy=np.__version__,hidden_units=24,exploration=.10)
        save(DATA/f"train_{stage}.json",report)
        del samples,val
        print("total elapsed",round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()
