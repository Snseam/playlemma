"""Read-only verification of the two frozen main match batches."""
from pathlib import Path
import json
from collections import Counter
from hashlib import sha256
from challenge.stats import stats,verify
from .evaluate import D
def main():
    src=Path('v13_data/protocol.json')
    h=sha256(src.read_bytes()).hexdigest()
    assert h=='2ed88376733cbf5ffc53be80d3246aa2195b4226fcb673f297dc511dc9e2d69c'
    cfg=json.loads(src.read_bytes())
    assert cfg['config']=={'specialist':True}
    for k,v in cfg['files'].items():
        assert sha256(Path(k).read_bytes()).hexdigest()==v,k
    allpairs=[]
    result=dict(protocol=h)
    for name,mode,start,n in cfg['tasks']:
        if mode!='deep':continue
        fn=src.parent/'formal'/(name+'.jsonl')
        pairs=[json.loads(line)['games'] for line in fn.open()]
        assert len(pairs)==n and all(a['seed']==b['seed']==start+i for i,(a,b) in enumerate(pairs))
        audit=verify(pairs)
        allpairs.extend(pairs)
        result[name]=dict(stats=stats(pairs,draws=20000,seed=802346),replay=audit,sha256=sha256(fn.read_bytes()).hexdigest())
    result['descriptive']=stats(allpairs,draws=20000,seed=802346)
    result['same_actions']=sum(a['steps']==b['steps'] for a,b in allpairs)
    from pp45.engine import deal
    changes=Counter()
    for a,b in allpairs:
        s=deal(a['seed'])
        for i,j in zip(a['steps'],b['steps']):
            if i!=j:
                changes[len(s.hands[1-s.turn])]+=1
                break
            s=s.play(s.actions()[i])
    assert set(changes).issubset({1,2,3}) and sum(changes.values())+result['same_actions']==len(allpairs)
    result['first_difference_opponent_cards']=changes
    (D/'specialist-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for r in [result['deep-A']['stats'],result['deep-B']['stats'],result['descriptive']]:
        print(r['win_rate'],r['net'],r['sign'])
    print(changes,result['same_actions'])
if __name__=='__main__':main()
