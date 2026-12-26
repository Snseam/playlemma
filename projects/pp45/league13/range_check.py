"""Held-out diagnostic only. Never feed these hands into an actor."""
from .arena import *
from .trees import D,write
from pp45.engine import show
from pp45.player import label
from v13.ending import worlds
from v13.compact import Specialist
import numpy as np
def main():
    f=Specialist();rows=[]
    for name in ('A','B'):
        for item in load(D/'formal'/(name+'.jsonl')):
            a,b=item['games']['specialist']
            if a['steps']==b['steps']:continue
            s=deal(item['seed'])
            for i,j in zip(a['steps'],b['steps']):
                if i!=j:break
                s=s.play(s.actions()[i])
            v=View.from_state(s)
            new,old=(i,j) if s.turn==0 else (j,i)
            move=v.actions[new]
            if move.kind!='pair' or v.actions[old].kind!='single' or v.target:continue
            hh,w=zip(*worlds(v));w=np.array(w,dtype=float);w/=w.sum()
            post=f.weights(v,hh)*w;post/=post.sum()
            # Only compare hidden-hand properties, without giving the truth to a policy.
            def cover(h):return any(r>move.rank and h.count(r)>=2 for r in set(h))
            event=np.array(list(map(cover,hh)))
            rows.append(dict(seed=item['seed'],hand=show(v.hand),pair=label(move),alt=label(v.actions[old]),other=v.opp_n,
                support=len(hh),prior=float(w@event),posterior=float(post@event),covered=cover(s.hands[1-s.turn]),net=a['score']+b['score']))
    out=dict(rows=rows,count=len(rows),actual=sum(r['covered'] for r in rows),net=sum(r['net'] for r in rows),
        prior_count=sum(r['prior'] for r in rows),posterior_count=sum(r['posterior'] for r in rows))
    print(out);write(D/'range.json',out)
if __name__=='__main__':main()
