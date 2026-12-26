"""Replay the RunFast adapter on every nonforced runfast choice."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from .generate import OUT
from runfast.agent import default,semantics
from pp45.engine import deal
from pp45.player import View
from pp45.arena import save

def verify(name):
    src=OUT/name/'games.jsonl'
    model=default()
    c=Counter()
    gaps=[]
    for line in src.read_text().splitlines():
        for g in json.loads(line):
            c['games']+=1
            s=deal(g['seed'])
            for j,a in enumerate(g['steps']):
                v=View.from_state(s)
                if v.seat!=g['seat'] and len(v.actions)>1:
                    i,info=model.decide(v)
                    if i!=a:raise ValueError((name,g['seed'],j,'move mismatch'))
                    c['decisions']+=1
                    for k in ('actions','mapped','unmapped','masked','skeletons','override','fallback','kicker_projection'):
                        c[k]+=int(info[k])
                    if info['unmapped']:
                        for k,m in enumerate(v.actions):
                            if not semantics(m):
                                gaps.append(dict(seed=g['seed'],seat=v.seat,ply=j+1,kind=m.kind,
                                                cards=list(m.cards),chosen=k==a))
                s=s.play(v.actions[a])
            if (s.scores[g['seat']],s.winner)!=(g['score'],g['winner']):raise ValueError("score mismatch")
    if len(gaps)!=c["unmapped"] or c["mapped"]+len(gaps)!=c["actions"]:raise ValueError("coverage mismatch")
    print(name,dict(c))
    return dict(counts=dict(c),sha256=sha256(src.read_bytes()).hexdigest(),gaps=gaps)

if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    result={name:verify(name) for name in ["runfast","v9-runfast"]}
    f=OUT/"runfast-coverage.json"
    if a.write and not f.exists():save(f,result)
    if result!=json.loads(f.read_text()):raise ValueError('changed replay')
