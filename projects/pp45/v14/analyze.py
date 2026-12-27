import json,sys
from collections import defaultdict
from .inputs import deal,View,D,np

def diagnose(paths):
    for mode in ('deep','specialist'):
        bins=defaultdict(list)
        for path in paths:
            for line in open(path):
                row=json.loads(line);a,b=row['games'][mode];s=deal(a['seed'])
                for x,y in zip(a['steps'],b['steps']):
                    if x!=y:break
                    s=s.play(s.actions()[x])
                if s.winner is not None:continue
                v=View.from_state(s)
                diff=[int(a['winner']==0)+int(b['winner']==1)-1,a['score']+b['score']]
                for tag in (v.opp_n,'all','lead' if not v.target else 'reply',('long' if len(v.hand)>v.opp_n else 'short')):
                    bins[str(tag)].append(diff)
        print(mode)
        for tag,x in sorted(bins.items()):
            z=np.array(x)
            print(tag,len(x),z.sum(0),np.abs(z).sum(0),z.min(0),z.max(0))
if __name__=='__main__':diagnose(sys.argv[1:])
