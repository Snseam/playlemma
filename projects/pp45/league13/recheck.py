"""Recheck frozen protocols, complete journals, actual policy calls, separation and GPU game construction."""
from .formal import *
from .confirm import check
from .player import League
from .arena import load
from .trees import Game,prefix
from .encode import features
from pp45.engine import deal
from pp45.player import View
from v12.deep import choose
from v13.compact import Specialist
import numpy as np
LOCK='845853b2eac49539e8b30f9696b0917928c22f5519cb3c3a0441c02cb42239d2'
def verify():
    assert digest(D/'protocol.json')==LOCK and read(D/'protocol.json')==plan()
    assert read(D/'receipt.json')==check(D)
    cand=League();opps=dict(deep=choose,specialist=Specialist())
    result=read(D/'results.json')
    files=[];calls=0;deals=set();recorded={}
    for name,start,n in plan()['pairs']:
        path=D/'formal'/(name+'.jsonl');rows=load(path,start)
        assert len(rows)==n and result[name]==evaluate([path])
        assert not deals.intersection(range(start,start+n))
        deals.update(range(start,start+n));files.append(path)
        for mode,fn in opps.items():
            different=[x for x in rows if x['games'][mode][0]['steps']!=x['games'][mode][1]['steps']]
            recorded[name+mode]=len(different)
            for item in rows[:2]+different[:3]:
                for g in item['games'][mode]:
                    s=deal(g['seed'])
                    for j in g['steps']:
                        v=View.from_state(s)
                        if len(v.actions)>1:
                            assert j==(fn if s.turn!=g['seat'] else cand)(v)
                            calls+=1
                        s=s.play(v.actions[j])
    assert result['combined']==evaluate(files)
    seeds={int(p.stem) for p in (D/'pack').glob('*.npz')}
    assert len(seeds)==144 and not seeds&deals
    for subset in ('cal','test'):
        a=read(D/(subset+'-results.json'))
        keys=read(D/(subset+'.json'))
        assert [z['seed'] for z in a['cases']]==keys
        assert not set(keys)&(seeds|deals)
        seeds.update(keys)
    hands=lambda k:tuple(sorted(deal(k).hands))
    assert len({hands(k) for k in deals|seeds})==len(deals)+len(seeds)
    prod=0
    for path in sorted((D/'pack').glob('*.npz'))[::43]:
        g=Game(prefix(int(path.stem)))
        with np.load(path) as z:
            assert np.array_equal(g.idx,z['idx']) and np.array_equal(g.values,z['pay']) and z['mass']==g.weight
            for p,pl in enumerate(g.players):
                x=z['x'+str(p)];a=z['a'+str(p)]
                for j,(v,(parent,ids)) in enumerate(pl.info.items()):
                    assert np.array_equal(a[j],[parent,*ids,*([-1]*(3-len(ids)))])
                    assert np.array_equal(x[j],features(v).astype('f2'));prod+=1
    print('verified',calls,prod,flush=True)
    return dict(protocol=LOCK,hashes={p.name:digest(p) for p in files},rescored=calls,changed_deals=recorded,pack_features=prod,
                distinct_deals=len(seeds|deals),games=4*len(deals))
if __name__=='__main__':write(D/'verified.json',verify())
