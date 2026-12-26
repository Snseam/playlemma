"""Recompute the eight-interval sensitivity check and the first-difference breakdown."""
from collections import Counter
import numpy as np
from .verify import D,DATA,read,journal,require,digest,summary
from pp45.engine import deal
from pp45.arena import save
from challenge.stats import verify

def interval(values,seed):
    x,c=np.unique(values,return_counts=True)
    n=len(values)
    rng=np.random.default_rng(seed)
    means=(rng.multinomial(n,c/n,size=100000)*x).sum(axis=1)/n
    return np.quantile(means,[.05/16,1-.05/16]).tolist()

def main():
    results=read(D/'confirmation.json');cfg=read(D/'protocol.json')
    bounds={};stages=Counter();net=Counter()
    for name,s in results['matches'].items():
        pairs=journal(D/name)
        require(digest(D/name/'games.jsonl')==s['games_sha256'],'Changed journal')
        start=cfg['batches'][name.split('-')[1]]
        w=[sum(g['winner']==g['seat'] for g in pair)/2 for pair in pairs]
        points=[sum(g['score'] for g in pair)/2 for pair in pairs]
        bounds[name]=dict(win=interval(w,start+1),net=interval(points,start+2))
        if name.startswith('V9-'):
            for (a,b),win in zip(pairs,w,strict=True):
                if a['steps']==b['steps']:
                    require(win==.5 and a['score']==-b['score'],'Unexpected symmetry')
                    stages['identical']+=1;continue
                state=deal(a['seed'])
                for i,j in zip(a['steps'],b['steps']):
                    if i!=j:break
                    state=state.play(state.actions()[i])
                else:raise ValueError('Prefix game')
                left=str(len(state.hands[1-state.turn]))
                stages[left]+=1;net[left]+=int(2*win)-1
    require(sum(stages.values())==28000 and sum(net.values())==306,'Breakdown')
    controls=DATA/'controls';plan=read(controls/'plan.json')
    audit={}
    for op,mode in plan['trials']:
        path=controls/(op+'-'+mode);pairs=journal(path)
        s=read(path/'summary.json')
        require(digest(path/'games.jsonl')==s['journal'] and verify(pairs)==s['replay'],path)
        require(len(pairs)==plan['n'] and all(a[0]['seed']==plan['start']+i for i,a in enumerate(pairs)),path)
        require(all(s[k]==v for k,v in summary(pairs).items()),path)
        audit[path.name]=s['replay']
    out=dict(post_hoc=True,draws=100000,unit='whole deal',confidence=.99375,intervals=bounds,
        v9_first_difference_by_cards=dict(stages),v9_net_wins_by_cards=dict(net),controls=audit)
    save(DATA/'sensitivity.json',out)
    print(bounds,stages,net)
if __name__=='__main__':main()
