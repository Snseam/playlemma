"""Frozen unilateral challenger, with no test-set adaptation."""
from .arena import *
from v12.player import HASHES,load_spec
from v12.deep import HASH,spec
def plan():
    tasks=[]
    for name,start,n in [('A',743000001,2048),('B',744000001,2048)]:
        for mode in ['deep','pure','strict','time','v11']:
            tasks.append([mode+'-'+name,mode,start,n if mode=='deep' else 512])
    tasks.sort(key=lambda x:x[1]!='deep')
    paths=['v13/'+s for s in ('evidence.py','arena.py','features.cpp','player.py','compact.py','ending.py','final.py')]
    paths+=['v13_data/weights.json','v13_data/fast/best.npz','v13_data/fast/report.json']
    for p in [spec(),*[load_spec(m) for m in HASHES]]:
        for f,h in p['files'].items():
            if '/cache/' not in f:
                assert digest(ROOT/f)==h
                paths.append(f)
    return dict(tasks=tasks,config=dict(specialist=True),baselines=dict(HASHES,deep=HASH),
      files={k:digest(ROOT/k) for k in sorted(set(paths))},
      primary='full-game net per game vs deep, independent paired bootstrap 95% lower >0 on A and B. Win is secondary. 20 endpoint Bonferroni sensitivity. No extra deals.',
      scope='unrestricted cost, one frozen policy, physical deals and starter held fixed within each pair; historical opponents share first 512 deals in each block. No equal-cost claim.')
if __name__=='__main__':
    f=D/'protocol.json'
    if not f.exists():write(f,plan())
    assert plan()==read(f)
    print(digest(f),flush=True)
    run(D/'formal',read(f)['config'],read(f)['tasks'])
