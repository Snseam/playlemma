"""Descriptive attribution only, with no update of the registered player."""
from .verify import *
from pp45.player import label
from pp45.engine import show
from collections import defaultdict
def main():
    bins=defaultdict(Counter);examples=[];f=Specialist()
    for file in sorted(D.glob('formal/deep-*.jsonl')):
        for row in file.open():
            a,b=json.loads(row)['games']
            gain=a['score']+b['score']
            if a['steps']==b['steps']:assert gain==0;continue
            s=deal(a['seed'])
            for i,j in zip(a['steps'],b['steps']):
                if i!=j:break
                s=s.play(s.actions()[i])
            v=View.from_state(s);assert v.opp_n<=3
            me,opp=(i,j) if s.turn==0 else (j,i)
            assert f(v)==me and deep.choose(v)==opp
            exact=v.opp_n==2 and len(v.hand)<=3
            tag='exact2' if exact else str(v.opp_n)
            bins[tag].update(dict(deals=1,net=gain,positive=int(gain>0),negative=int(gain<0),
                                  wins=int(a['winner']==0)+int(b['winner']==1)-1))
            if gain:
                examples.append(dict(seed=a['seed'],seat=s.turn,hand=show(v.hand),opponent_count=v.opp_n,
                    target=label(v.target) if v.target else None,history=[[p,label(m)] for p,m in v.history],
                    new=label(v.actions[me]),old=label(v.actions[opp]),pair_net=gain,
                    changed_win=a['winner']==b['winner'],category=tag,
                    new_path=[int(x) for x in (a,b)[s.turn]['steps'][len(v.history):]],
                    old_path=[int(x) for x in (b,a)[s.turn]['steps'][len(v.history):]]))
    write(D/'divergence.json',dict(bins=dict(bins),examples=examples))
    print(bins,len(examples))
if __name__=='__main__':main()
