"""Full-policy spot replay without family prefix reuse on the independent sample."""
from .matches import read,digest,ROOT,OUT,score,View,deal,choose,Specialist,write,json,np
from .adapt import Adaptive
from .matches import Extra
def verify():
    plan=read(OUT/'adaptive-plan.json')
    assert all(digest(ROOT/p)==h for p,h in plan['sha'].items())
    rows=[json.loads(s) for s in (OUT/'adaptive.jsonl').open()]
    assert len(rows)==plan['n']
    for i,r in enumerate(rows):
        assert all(g['seed']==plan['start']+i for p in r.values() for g in p)
    assert score(rows)==read(OUT/'adaptive-scores.json')
    policy=Adaptive('safe');extra=Extra();extra.coef=np.array(read(OUT/'robust.json')['weights'])
    specialist=Specialist();checked=0;actions=0
    for j in (0,71,151,278,401,530,629,770,820,912,971,1023):
        for name,pair in rows[j].items():
            variant,other=name.split('-')
            for g in pair:
                s=deal(g['seed'])
                for i in g['steps']:
                    v=View.from_state(s)
                    if v.seat==g['seat']:
                        if variant=='extra' and len(v.hand)>3 and v.opp_n in (2,3):f=extra
                        else:f=policy
                    else:f=choose if other=='deep' else specialist
                    assert f(v)==i
                    s=s.play(v.actions[i]);actions+=1
                assert s.winner==g['winner'] and s.scores[g['seat']]==g['score']
                checked+=1
    write(OUT/'adaptive-verified.json',dict(replayed=8*len(rows),uncached_games=checked,actions=actions,sha=digest(OUT/'adaptive.jsonl')))
    print(checked,actions)
if __name__=='__main__':verify()
