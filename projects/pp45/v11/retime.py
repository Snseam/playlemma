"""Supplemental single-thread timing on unreweighted, completed contest positions."""
from . import arena,confirm
from v10 import measure as clock
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save
from compact.quick import fast
from pathlib import Path
from random import Random
import json

def sample(folder,seed):
    rng=Random(seed)
    games=[json.loads(line) for line in (folder/'games.jsonl').read_text().splitlines()]
    for pair in rng.sample(games,48):
        for g in pair:
            state=deal(g['seed'])
            for ply,a in enumerate(g['steps']):
                v=View.from_state(state)
                if len(v.actions)>1:
                    owner='V11' if v.seat==g['seat'] else folder.name.split('-')[0]
                    yield dict(match=folder.name,seed=g['seed'],seat=g['seat'],ply=ply,owner=owner,action=a),v
                state=state.play(v.actions[a])

def main():
    folder=Path('v11_data/confirmation');plan=confirm.protocol(folder)
    out=folder.parent/'retime.json'
    if out.exists():raise FileExistsError(out)
    archived=json.loads((folder/'confirmation.json').read_text())
    anchor=fast()
    loaded={key:arena._factory(c) for key,c in dict(V11=plan['candidate'],**plan['references']).items() if key!='K8'}
    clock.assert_private_caches(loaded,anchor)
    for _,v in list(sample(folder/'V9-A',999084))[:70]:
        for f in loaded.values():clock._call(f,v)
    views=[]
    for i,k in enumerate(archived['matches']):views.extend(sample(folder/k,307500+i))
    rng=Random(726049);rng.shuffle(views)
    rows=[];diff=0
    for meta,v in views:
        order=list(loaded);rng.shuffle(order)
        results={k:clock._call(loaded[k],v) for k in order}
        key='K8fast' if meta['owner']=='K8' else meta['owner']
        diff+=results[key]['action']!=meta['action']
        rows.append(dict(**meta,results=results,order=order,opp_n=v.opp_n))
    summary={k:clock._summary(rows,k,20) for k in loaded}
    save(out,dict(description='Post-confirmation timing only. 48 whole deals per match, all nonforced positions. Equal clocks on identical inputs.',summary=summary,disagreements=diff,rows=rows))
    for k,s in summary.items():print(k,s['n'],s['thread_cpu_ms']['mean_ms'],s['wall_ms']['mean_ms'],s['wall_ms']['p95_ms'])
    print('action disagreements',diff)

if __name__=='__main__':main()
