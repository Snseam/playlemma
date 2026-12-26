"""Contrastive estimation. A hidden positive is used only in supervised training."""
from .evidence import *
from pp45.engine import deal
from pp45.player import View
from gpu.sample_fast import sample_hands
from concurrent.futures import ProcessPoolExecutor
import gzip
def corpus():
    out=[];manifest={}
    for lab,start in zip(['sized','sizeda','sizedb'],[716140001,716160001,716170001]):
        folder=ROOT/'fleet_v12_data/results'/(lab+'-cn1')
        job=read(folder/'jobs.json');cfg=job['fixtures']['sized'][0]
        cfg.update(roller=cfg.pop('rollfile'),roller_sha=cfg.pop('rollsha'))
        assert cfg==spec()['matches'][0]['first'] and read(folder/'verified.json')['verified']
        for p in sorted(folder.glob('out/*/sized.jsonl')):
            manifest[str(p.relative_to(ROOT))]=digest(p)
            for row in p.open():
                games=json.loads(row)
                assert all(g['seed']==start and g['seat']==i for i,g in enumerate(games))
                start+=1;out.append(games)
    assert len(out)==12288
    with gzip.GzipFile(D/'traces.gz','wb',mtime=0) as f:
        for pair in out:f.write((json.dumps(pair,separators=(',',':'))+'\n').encode())
    write(D/'inputs.json',dict(sha=digest(D/'traces.gz'),files=manifest))
def block(rows):
    result=[]
    for pair in rows:
        for g in pair:
            s=deal(g['seed']);assert s.turn==g['first']
            for i in g['steps']:
                v=View.from_state(s)
                if s.turn!=g['seat'] and len(v.actions)>1 and 1<v.opp_n<15 and not any(a.cards==v.hand for a in v.actions):
                    neg=sample_hands(v.hand,v.opp_n,v.history,v.seat,15)
                    if len(neg)==15:
                        x=evidence(v,(s.hands[g['seat']],)+neg)
                        result.append((g['seed'],v.opp_n,x))
                s=s.play(v.actions[i])
            assert s.winner==g['winner'] and s.scores[g['seat']]==g['score']
    return result
def fit(x,train):
    a=x[train];b=x[~train]
    scale=np.maximum(.08,a.std(axis=1).mean(axis=0))
    z=(a-a.mean(1,keepdims=True))/scale
    def loss(q):
        q=q-q.max(1,keepdims=True)
        return float(np.mean(np.log(np.exp(q).sum(1))-q[:,0]))
    w=np.zeros(z.shape[-1]);ridge=.00035
    for _ in range(18):
        t=z@w;t-=t.max(1,keepdims=True);p=np.exp(t);p/=p.sum(1,keepdims=True)
        m=(p[:,:,None]*z).sum(1)
        grad=(m-z[:,0]).mean(0)+ridge*w
        flat=z.reshape(-1,len(w))
        h=(flat.T@(p.reshape(-1,1)*flat)-m.T@m)/len(z)
        step=np.linalg.solve(h+ridge*np.eye(len(w)),grad)
        alpha=1
        while alpha>1e-5 and loss(z@(w-alpha*step))+ridge*np.sum((w-alpha*step)**2)/2>loss(z@w)+ridge*np.sum(w**2)/2:alpha/=2
        w-=alpha*step
        if np.linalg.norm(step)<1e-6:break
    weights=w/scale
    return dict(train=len(a),valid=len(b),parameters=weights.tolist(),baseline=loss(b[:,:,0]*.8),nll=loss(b@weights),train_nll=loss(a@weights))
if __name__=='__main__':
    if not (D/'traces.gz').exists():corpus()
    assert read(D/'inputs.json')['sha']==digest(D/'traces.gz')
    model()
    rows=[json.loads(r) for r in gzip.open(D/'traces.gz')]
    with ProcessPoolExecutor(8) as pool:
        records=[e for batch in pool.map(block,[rows[i:i+32] for i in range(0,len(rows),32)]) for e in batch]
    seeds,n,x=map(np.asarray,zip(*records));print('features',x.shape,flush=True)
    split=seeds<716170001
    y={}
    for name,mask in [('all',n>0),('early',n>6),('late',n<=6)]:
        y[name]=fit(x[mask],split[mask]);print(name,y[name],flush=True)
    write(D/'weights.json',y)
