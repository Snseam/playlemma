"""One diagnostic example. Only the first action is changed."""
from collections import Counter
from functools import lru_cache
from pp45.player import View,label
from pp45.engine import parse
from v12.deep import choose
from .endgame import ranges, prefix, public_root
import json

def compare(seed=746000053, cards='4K'):
    h = prefix(seed)
    frozen = lru_cache(None)(choose)
    p = 1-h[-1][0]
    counts = Counter()
    target = parse(cards)
    for hands,w in ranges(h):
        if hands[p]!=target:
            continue
        s = public_root(h,hands)
        v = View.from_state(s)
        for move in v.actions:
            t=s.play(move)
            while t.winner is None:
                obs=View.from_state(t)
                t=t.play(obs.actions[frozen(obs)] if len(obs.actions)>1 else obs.actions[0])
            counts[label(move),t.scores[p],t.winner==p]+=w
    if not counts:
        raise ValueError(cards)
    out = dict(seed=seed, hand=cards, deep=label(v.actions[frozen(v)]), actions={})
    for m in v.actions:
        name=label(m)
        rows=[(n,score,win) for (a,score,win),n in counts.items() if a==name]
        total=sum(n for n,_,_ in rows)
        out['actions'][name]=dict(physical=total,net=sum(n*score for n,score,_ in rows)/total,
                                   win=sum(n*win for n,_,win in rows)/total,
                                   score_counts={str(score):n for n,score,_ in rows})
    return out

if __name__=='__main__':
    print(json.dumps(compare(),ensure_ascii=False,indent=2))
