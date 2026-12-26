"""Descriptive first divergence by public decision, no changes to the games."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
from pp45.engine import deal
from pp45.player import View

def table(f):
    a=defaultdict(Counter);n=0
    for line in f.read_text().splitlines():
        pair=json.loads(line);u,w=pair;n+=1
        if u['steps']==w['steps']:continue
        s=deal(u['seed'])
        for i,j in zip(u['steps'],w['steps']):
            if i!=j:break
            s=s.play(s.actions()[i])
        v=View.from_state(s)
        diff=sum(g["seat"]==g["winner"] for g in pair)-1
        net=sum(g['score'] for g in pair)
        cat='opening' if not v.history else 'other-lead' if v.target is None else 'reply'
        for feat in [cat,cat+'-'+('early' if len(v.hand)>=9 else 'late'), 'any','opp-'+str((v.opp_n-1)//4),'self-'+str((len(v.hand)-1)//4)]:
            a[feat].update(n=1,win=diff,net=net)
    return dict(deals=n,**a)
if __name__=='__main__':
    for m in sys.argv[1:]:
        f=Path('v11_data/dev',m+'-V9')
        if not (f/'result.json').exists():continue
        r=table(f/'games.jsonl')
        print(m,{k:tuple(v.values()) for k,v in r.items() if k!='deals' and k not in ('reply','other-lead')})
        (f/'first-difference.json').write_text(json.dumps(r,indent=2)+'\n')
