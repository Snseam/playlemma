"""Candidate features and a small fitted self-play action advantage network."""
from collections import Counter
from functools import lru_cache
from math import tanh
from pathlib import Path
import json
from pp45.engine import remove, plays, legal
from .opponent import features as basic_features, NAMES

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "phase2_data"
FEATURES = (*NAMES[:-8], *("kind_"+k for k in NAMES[-8:]), "holding", "their_size", "target_rank", "free", "opponent_untouched",
            "own_untouched", "remaining", "after_one", "after_two", "largest_group", "run",
            "high_loose", "low_loose", "second", "top_pair", "big_pairs", "has_two",
            "has_ace", "has_king", "smallest", "highest", "two_group_cover", "forced_chain",
            "only_singletons", "control", "next_short", "unanswerable_by_length", "can_cover")


@lru_cache(maxsize=80000)
def shape(hand):
    if not hand:
        return (0.,)*15
    c=Counter(hand)
    loose = [r for r in c if c[r]==1]
    pairs = [r for r in c if c[r]>=2]
    ops=plays(hand)
    largest=max(len(m.cards) for m in ops)
    run=max((len(m.cards) for m in ops if m.kind in ("straight","pairs","plane")), default=0)
    full=largest==len(hand)
    two=not full and (largest==len(hand)-1 or any(
        len(m.cards)>=max(2,len(hand)-4) and len(set(remove(hand,m.cards)))==1 for m in ops))
    return (largest/15,run/12,sum(r>=12 for r in loose)/4,sum(r<=8 for r in loose)/5,
            (hand[-2] if len(hand)>1 else 0)/16,max(pairs,default=0)/16,
            sum(r>=11 for r in pairs)/4,float(16 in c),float(14 in c),c[13]/3,hand[0]/16,hand[-1]/16,
            float(two),float(full),float(len(loose)==len(hand)))


def encode(hand, count, target, m):
    rest=remove(hand, m.cards)
    return (*basic_features(hand,count,target,m),len(hand)/15,count/15,
            (target.rank if target else 0)/16,float(target is None),float(count==15),
            float(len(hand)==15),len(rest)/15,float(len(rest)==1),float(len(rest)==2),
            *shape(rest),float(m.rank>=13 and m.kind in ("single","pair")),
            float(count<=4),float(len(m.cards)>count and count<4),float(m.kind=="bomb" or m.rank>=14))


@lru_cache(maxsize=4)
def load(stage=2):
    d=json.loads((DATA/f"value_{stage}.json").read_text())
    if d["features"]!=list(FEATURES):
        raise ValueError("Network and feature schema differ")
    return d


def score(row, net):
    return sum(w*tanh(b+sum(a*x for a,x in zip(unit,row,strict=True)))
               for w,b,unit in zip(net["out"],net["bias"],net["hidden"],strict=True))


@lru_cache(maxsize=20000)
def predictions(hand, count, target, stage=2):
    moves=legal(hand,count,target)
    if len(moves)<2:
        return (0.,)*len(moves)
    model=load(stage)
    vals=[score(encode(hand,count,target,m),model) for m in moves]
    mean=sum(vals)/len(vals)
    return tuple(v-mean for v in vals)


def pick(hand,count,target,stage=2):
    moves=legal(hand,count,target)
    if len(moves)==1:
        return moves[0]
    values=predictions(hand,count,target,stage)
    return moves[max(range(len(moves)),key=values.__getitem__)]
