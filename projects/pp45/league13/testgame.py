from .trees import *
from .player import network,scores,features
from v13.evidence import read
from .stats import metric
def score(key):
    folder,seed,tags=key
    g=Game(prefix(seed));data=dict(np.load(D/folder/(str(seed)+'.npz')))
    assert np.array_equal(g.idx,data['idx']) and g.weight==data['mass']
    X={n:[data[n+str(p)].astype('i8') for p in range(2)] for n in ('deep','specialist')}
    for name in tags:
        net=network(name);x=[]
        for p,pl in enumerate(g.players):
            rows=list(pl.info)
            if rows:
                q=scores(net,np.stack([features(v) for v in rows]))
                ids={v:next((j for j,a in enumerate(v.actions) if a.cards==v.hand),int(np.argmax(y[:len(v.actions)]))) for y,v in zip(q,rows)}
                x.append(pl.policy(ids.__getitem__))
            else:x.append(np.ones(pl.n,dtype='i8'))
        X[name]=x
    out={}
    for name,x in X.items():
        e=g.audit(x,0);s=g.audit(x,1)
        row=dict(net=e['nashconv']/2,win=s['nashconv']*25,br=e['br_gain'])
        for base in ('deep','specialist'):
            b=X[base]
            row[base]=float(sum(g.grad(p,b[1-p],0)@x[p] for p in range(2))/(2*g.weight))
        out[name]=row
    return dict(seed=seed,types=g.count,mass=g.weight,infos=sum(len(p.info) for p in g.players),scores=out)
def run(folder,tags):
    ids=read(D/(folder+'.json'))
    with ProcessPoolExecutor(6) as pool:cases=list(pool.map(score,[(folder,k,tags) for k in ids]))
    out=dict(cases=cases,summary={})
    for name in cases[0]['scores']:
        m=out['summary'][name]={}
        for goal in ('net','win','deep','specialist'):
            m[goal]=float(np.mean([a['scores'][name][goal] for a in cases]))
        for ref in ('deep','specialist'):
            for goal in ('net','win'):
                diff=np.array([a['scores'][name][goal]-a['scores'][ref][goal] for a in cases])
                rng=np.random.default_rng(75100)
                ci=np.quantile(diff[rng.integers(0,len(diff),(30000,len(diff)))].mean(1),[.025,.975])
                m[goal+'_vs_'+ref]=[float(diff.mean()),*ci.tolist(),int((diff<0).sum())]
    write(D/(folder+'-results.json'),out)
    print(out['summary'],flush=True)
    return out
if __name__=='__main__':
    if sys.argv[1]=='cal':
        tags=['safe','pool','guard'];out=run('cal',tags)
        loss={k:v['net']+.01*v['win'] for k,v in out['summary'].items() if k in tags}
        write(D/'choice.json',dict(tag=min(loss,key=loss.get),loss=loss))
    elif sys.argv[1]=='test':run('test',[read(D/'choice.json')['tag']])
