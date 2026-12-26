"""Accounting identity for score and paired first divergence. No data used for training."""
from .contest import ROOT,save,require,deal,View
from .audit import D,read
from collections import Counter,defaultdict
import json,sys
import numpy as np

def accounting(g):
    seat=g['seat'];w=g['winner'];n=g['left'][1-w];sign=1 if seat==w else -1
    bombs=10*(g['bombs'][seat]-g['bombs'][1-seat])
    vals=[sign*n if n<15 else 0,sign*30 if n==15 else 0,bombs]
    require(sum(vals)==g['score'],'score')
    return vals+[int(sign==1 and n==15),int(sign==-1 and n==15),g['score'],sign]
def phase(a,b):
    s=deal(a['seed'])
    for i,j in zip(a['steps'],b['steps']):
        if i!=j:
            v=View.from_state(s)
            return 'open' if not v.history else 'late' if v.opp_n<=6 else 'follow' if v.target else 'regain'
        s=s.play(View.from_state(s).actions[i])
    require(a['steps']==b['steps'],'bad prefix')
    return 'same'
def summarize(paths):
    groups=defaultdict(list)
    for p in paths:
        for line in (p/'games.jsonl').read_text().splitlines():
            a,b=json.loads(line)['games']
            row=np.add(accounting(a),accounting(b))
            groups['total'].append(row);groups[phase(a,b)].append(row)
    n=2*len(groups['total'])
    result={}
    for k,rows in groups.items():
        y=np.array(rows);s=y.sum(0)
        result[k]=dict(deals=len(rows),ordinary=int(s[0]),shutout=int(s[1]),bombs=int(s[2]),shutout_wins=int(s[3]),shutout_losses=int(s[4]),score=int(s[5]),extra_wins=int(s[6]//2),contribution=float(s[5]/n))
    return result
if __name__=='__main__':
    for name in sys.argv[1:]:
        folder=D/('formal-'+name)
        for op in ['V11','K48']:
            paths=[folder/(op+'-'+x) for x in 'AB' if (folder/(op+'-'+x)/'summary.json').is_file()]
            if paths:
                result=summarize(paths)
                print(name,op,len(paths),result,flush=True)
                if len(paths)==2:save(folder/('attribution-'+op+'.json'),result)
