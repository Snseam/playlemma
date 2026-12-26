"""Describe first observed action disagreement. No causal interpretation."""
from collections import defaultdict,Counter
import json
from pp45.engine import deal
from .evaluate import D
def main():
    total=defaultdict(Counter)
    for name in ['deep-A','deep-B']:
        for line in open('v13_data/formal/'+name+'.jsonl'):
            a,b=json.loads(line)['games']
            s=deal(a['seed'])
            for x,y in zip(a['steps'],b['steps']):
                if x!=y:
                    phase=str(len(s.hands[1-s.turn]))
                    break
                s=s.play(s.actions()[x])
            else:
                assert a['steps']==b['steps']
                phase='same'
            w=sum(g['winner']==g['seat'] for g in [a,b])
            pts=a['score']+b['score']
            total[phase].update(deals=1,extra=w-1,score=pts,sweeps=(w!=1),split_score=pts if w==1 else 0,nonzero=pts!=0)
    assert sum(v['deals'] for v in total.values())==4096 and sum(v['score'] for v in total.values())==103
    print(dict(total))
    (D/'components.json').write_text(json.dumps(dict(total),indent=2)+'\n')
if __name__=='__main__':main()
