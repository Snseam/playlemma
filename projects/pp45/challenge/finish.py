"""V7.1 experimental correction. Never applied to the frozen confirmation runs."""
from collections import Counter
import json
from random import Random
from pp45.arena import save
from pp45.engine import DECK, PASS, RANKS, State, legal, parse, remove, show
from pp45.player import View, label
from .student import OUT
from .study import load
from .confirm import BATCHES


def guaranteed_bomb(v):
    if not any(m.cards==v.hand for m in v.actions) or len(v.hand)<6:return None
    bombs=[(i,m) for i,m in enumerate(v.actions) if m.kind=="bomb"]
    if not bombs:return None
    pool=Counter(remove(DECK,v.hand+tuple(c for _,m in v.history for c in m.cards)))
    for i,m in reversed(bombs):
        if v.opp_n>=4 and any(pool[r]>=4 and r>m.rank for r in RANKS):continue
        rest=remove(v.hand,m.cards)
        if any(a.cards==rest for a in legal(rest,v.opp_n)):return i
    return None


def choose(v):
    idx=guaranteed_bomb(v)
    if idx is not None:return idx
    cfg=BATCHES["A"]
    return load(cfg["weights"]).choose(v,**cfg["search"])


def example():
    s=State((parse("3456789TJQQQQ66"),parse("334455778899JJK")))
    opening=next(a for a in s.actions() if a.cards==parse("3456789TJ"))
    return s.play(opening).play(PASS)


def compare(s):
    v=View.from_state(s)
    base=BATCHES["A"]
    original=load(base["weights"]).choose(v,**base["search"])
    corrected=choose(v)
    direct=s.play(v.actions[original])
    if direct.winner is None:raise AssertionError("Original did not take immediate finish")
    after=s.play(v.actions[corrected])
    if after.actions()!=(PASS,):raise AssertionError("Bomb can be answered")
    after=after.play(PASS)
    finish=View.from_state(after)
    end=after.play(finish.actions[choose(finish)])
    if end.winner!=direct.winner or end.scores[s.turn]-direct.scores[s.turn]!=10:
        raise AssertionError("Not a guaranteed improvement")
    return dict(hand=show(v.hand),opponent=v.opp_n,v7=label(v.actions[original]),
                fix=label(v.actions[corrected]),v7_score=direct.scores[s.turn],fix_score=end.scores[s.turn])


def test_cases():
    # Engine-reachable, constructed endings. Not sampled from on-policy play.
    good=skipped=0
    examples=[]
    rng=Random(88300217)
    for symbol in "3456789TJK":
        h=parse("3456789TJQQQQ"+2*symbol)
        stock=list(remove(DECK,h))
        for j in range(100):
            rng.shuffle(stock)
            s=State((h,tuple(sorted(stock[:15]))))
            s=s.play(next(m for m in s.actions() if m.cards==parse("3456789TJ")))
            if s.actions()!=(PASS,):
                skipped+=1
                continue
            s=s.play(PASS)
            row=compare(s)
            if not examples or examples[-1]["hand"]!=row["hand"]:examples.append(row)
            good+=1
    return dict(example=compare(example()),seed=88300217,attempted=1000,
                excluded_legal_reply=skipped,checked=good,examples=examples,
                interpretation="Constructed conditional exercise only. No population effect estimate.")


if __name__=="__main__":
    data=test_cases()
    path=OUT/"finish.json"
    if not path.exists():save(path,data)
    if data!=json.loads(path.read_text()):raise ValueError("Changed exercise")
    print(data["example"],data["checked"])
