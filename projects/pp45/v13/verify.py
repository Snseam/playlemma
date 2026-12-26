"""Full-game, deal-clustered inference. Verify legal settlement and rescore sampled actions."""
from .arena import *
from .final import plan
from .compact import Specialist
from challenge.stats import verify,sign_test
from .resources import audit
import random,gzip
LOCK='2ed88376733cbf5ffc53be80d3246aa2195b4226fcb673f297dc511dc9e2d69c'
def metric(x):
    x=np.asarray(x,dtype=float)
    v,c=np.unique(x,return_counts=True)
    b=np.random.default_rng(130673).multinomial(len(x),c/len(x),size=100000)@v/len(x)
    return dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),
                ci_adjusted=np.quantile(b,[.025/20,1-.025/20]).tolist())
def summary(pairs):
    x=[sum(g['score'] for g in p)/2 for p in pairs]
    w=[sum(g['winner']==g['seat'] for g in p)/2 for p in pairs]
    net=metric(x);win=metric(w)
    return dict(deals=len(pairs),games=2*len(pairs),net=net,win=win,
        primary=net['ci95'][0]>0,sign=sign_test(w.count(1),w.count(0)),sweeps=[w.count(1),w.count(.5),w.count(0)],
        different=sum(a['steps']!=b['steps'] for a,b in pairs),nonzero=sum(t!=0 for t in x),
        half_NashConv_estimate=max(0.,net['mean']),half_NashConv_lower=max(0.,net['ci95'][0]),
        reverse_lower=max(0.,-net['ci95'][1]))
def rescore(pairs,mode):
    me=Specialist();them=opponent(mode);calls=0
    sample=random.Random(73025).sample(pairs,6)
    for p in sample:
        for g in p:
            s=deal(g['seed'])
            for step in g['steps']:
                v=View.from_state(s)
                if len(v.actions)>1:
                    expected=(me if s.turn==g['seat'] else them)(v)
                    assert step==expected,(mode,g['seed'],v,step,expected)
                    calls+=1
                s=s.play(v.actions[step])
    return calls
def main():
    assert digest(D/'protocol.json')==LOCK
    protocol=read(D/'protocol.json');assert plan()==protocol
    assert audit()==read(D/'resources.json')
    train={json.loads(row)[0]['seed'] for row in gzip.open(D/'traces.gz')}
    dev={json.loads(row)['games'][0]['seed'] for f in D.glob('dev/*.jsonl') for row in f.open()}
    assert len(train)==12288 and not dev&train
    modes={};cases={};allseeds=set()
    for name,mode,start,n in protocol['tasks']:
        file=D/'formal'/(name+'.jsonl')
        rows=[json.loads(line) for line in file.open()]
        pairs=[r['games'] for r in rows]
        assert len(rows)==n and all([g['seed'] for g in p]==[start+i]*2 and [g['seat'] for g in p]==[0,1] for i,p in enumerate(pairs))
        allseeds.update(range(start,start+n))
        modes.setdefault(mode,[]).extend(pairs)
        report=summary(pairs)
        report.update(sha=digest(file),replay=verify(pairs),rescored=rescore(pairs,mode),counts=dict(sum((Counter(r['counts']) for r in rows),Counter())))
        cases[name]=report
        print(name,report['win']['mean'],report['net']['mean'],report['net']['ci95'],flush=True)
    assert len(allseeds)==4096 and not allseeds.intersection(train|dev)
    def cards(seed):return tuple(sorted(deal(seed).hands))
    deck={cards(i) for i in allseeds}
    assert len(deck)==4096 and not any(cards(i) in deck for i in train|dev)
    out=dict(protocol=LOCK,cases=cases,combined={m:summary(x) for m,x in modes.items()},
             stable={m:all(cases[m+'-'+a]['primary'] for a in 'AB') for m in modes},
             verified=True,training=len(train),dev=len(dev),formal=len(allseeds),overlap=0)
    write(D/'verified.json',out)
if __name__=='__main__':main()
