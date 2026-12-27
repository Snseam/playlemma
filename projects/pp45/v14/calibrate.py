"""Validate GPU labels and measure calibration on the observed action."""
import sys,json,gzip,ctypes as C
from concurrent.futures import ProcessPoolExecutor
from .inputs import D,sha,encode,deal,View,np,sample_hands
from .player import Agent,shortlist
from functools import lru_cache

@lru_cache(1)
def setup():return Agent()

def task(item):
    name,index,games=item
    actor=setup()
    with np.load(D/name/f'p{index:04}.npz') as f:m=f['m'];z=f['z']
    worlds=z.shape[2]-1
    loc={(int(r[0]),int(r[1])):i for i,r in enumerate(m)}
    out=[];checks=0;tested=0
    for g in games:
        s=deal(g['seed'])
        for ply,a in enumerate(g['steps']):
            v=View.from_state(s)
            if (g['seed'],ply) in loc:
                k=loc[g['seed'],ply];r=m[k]
                ids=r[7:7+r[4]].tolist()
                assert a==r[5] and r[6]==10*(v.bombs[0]-v.bombs[1])
                q=actor.root.infer(v,(),0)[0]
                assert ids[:6]==shortlist(v,q,6,0,0)
                hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
                truth=s.hands[1-v.seat]
                if k%37==0:
                    assert actor.roller.lib.fast11_init(actor.buf.ctypes.data_as(C.POINTER(C.c_float)),len(actor.buf))
                    ref=np.array(actor.roller.evaluate(v,ids,hh+(truth,))).transpose(0,2,1)
                    assert np.array_equal(ref,z[k,:len(ids)])
                    checks+=1;tested+=ref.shape[0]*ref.shape[1]
                subset=min(192,worlds)
                x=encode(v,hh[:subset])
                old=actor.old.logits(x[:,:128])
                new=actor.post.logits(x)
                arr=z[k,:len(ids)].astype(float)
                for model,t,power,mix in [(0,old,.88 if v.opp_n<=6 else .8,.12),(1,new,.9,.06)]:
                    w=np.exp(power*(t-t.max()));w=mix/subset+(1-mix)*w/w.sum()
                    so=arr[:,:subset,0];sg=arr[:,:subset,1]
                    pred=so@w;win=sg@w
                    tail=((so+r[6])<=-6)@w
                    for j,i in enumerate(ids):
                        actual=arr[j,-1]
                        out.append([g['seed'],ply,v.opp_n,len(v.hand),model,j,i==a,q[i],pred[j],win[j],tail[j],actual[0],actual[1],r[6], (1 if g['winner']==v.seat else -1), g['score']*(1 if g['seat']==v.seat else -1)])
            s=s.play(v.actions[a])
    return out,checks,tested

def analyze(name):
    games=[json.loads(s) for s in gzip.open(D/'cache'/(name+'.gz'))]
    report=json.loads((D/name/'run.json').read_text())
    assert sha(D/'cache'/(name+'.gz'))==report['input']
    for p,_,h in report['parts']:assert sha(D/name/p)==h
    with ProcessPoolExecutor(7) as pool:results=list(pool.map(task,[(name,i,games[i:i+64]) for i in range(0,len(games),64)]))
    records=np.asarray([r for out,c,n in results for r in out])
    np.save(D/'cache'/(name+'.npy'),records)
    summary=dict(checked_positions=sum(c for _,c,n in results),checked_rollouts=sum(n for _,c,n in results),stats={})
    for model in (0,1):
        for low,high in [(2,3),(4,6),(7,9),(10,12),(2,12)]:
            x=records[(records[:,4]==model)&(records[:,2]>=low)&(records[:,2]<=high)]
            chosen=x[x[:,6]==1]
            y=chosen[:,15];pred=chosen[:,8]+chosen[:,13];p=chosen[:,10]
            z=(y<=-6).astype(float)
            top=x[x[:,5]==0];rel=x-top[np.cumsum(x[:,5]==0)-1]
            sel=(x[:,5]>0)&(rel[:,7]>=-.205)&(x[:,5]<6)
            f=rel[sel][:,[8,9,7]];target=rel[sel][:,11:13]
            coef=np.linalg.lstsq(f,target,rcond=None)[0]
            summary['stats'][f'{model}/{low}-{high}']=dict(n=len(y),net_mae=float(np.mean(abs(pred-y))),observed=float(z.mean()),
                  tail=float(p.mean()),brier=float(((p-z)**2).mean()),win_brier=float(np.mean(((chosen[:,9]-chosen[:,14])/2)**2)),
                  relative_net_mse=float(np.mean((f[:,0]-target[:,0])**2)),fit=coef.tolist())
    (D/(name+'-stats.json')).write_text(json.dumps(summary,indent=2))
    print(name,summary['checked_rollouts'],summary['stats']['0/2-12'],summary['stats']['1/2-12'])
if __name__=='__main__':analyze(sys.argv[1])
