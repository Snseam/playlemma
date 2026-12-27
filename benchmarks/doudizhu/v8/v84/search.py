"""Generate hostile hands by trump + legal final shape, without enumerating splits."""
from collections import Counter

from benchmarks.doudizhu.v8 import ceiling, certified, play
from engines.doudizhu.proof import position
from projects.doudizhu.rules import State, plays, remove
from research.doudizhu.trump_witness import threat, verify


def constructs(v):
    if v.landlord is None or v.target is not None or len(v.actions)<2:
        return
    finishes=[i for i,m in enumerate(v.actions) if m.cards==v.hand]
    if len(finishes)!=1:
        return
    unseen=position(v)
    pool=unseen.pool
    owners=[s for s in range(3) if not v.allies(v.seat,s)]
    seen=set()
    for trump in reversed(plays(pool,"bomb")):
        sizes={v.counts[s]-len(trump.cards) for s in owners}
        if max(sizes)<0:
            continue
        left=remove(pool,trump.cards)
        # Do not populate the small-hand LRU with the full unseen pool.
        tails={()} if 0 in sizes else set()
        if max(sizes)>0:
            tails.update(m.cards for m in plays.__wrapped__(left) if len(m.cards) in sizes)
        for tail in sorted(tails):
            hand=tuple(sorted(trump.cards+tail))
            if not Counter(unseen.reserved)<=Counter(hand):
                continue
            for s in owners:
                if len(hand)!=v.counts[s]:
                    continue
                hands=[v.hand]*3
                hands[s]=hand
                hands[3-v.seat-s]=remove(left,tail)
                hands=tuple(hands)
                if hands in seen:
                    continue
                seen.add(hands)
                state=State(hands,v.bottom,v.seat,v.history,v.bid,v.landlord,v.landlord)
                witness=threat(state,finishes[0])
                if witness is not None:
                    if state.actor()!=v:
                        raise ValueError("different actor observation")
                    yield witness,state


def eligible(v):
    return (v.landlord is not None and v.target is None and len(v.actions)>1
            and sum(v.counts)-len(v.hand)>12 and any(m.cards==v.hand for m in v.actions)
            and ceiling.constraints(v)[1]=="defer")


def certificate(v):
    if eligible(v):
        first=next(constructs(v),None)
        if first:
            witness,state=first
            return witness,state,verify(state,witness)


class Policy(certified.Policy):
    def choose(self,v,cropped=False):
        found=None if cropped else certificate(v)
        if not found:
            return super().choose(v,cropped)
        self.actor.review=None
        self.actor.changed=False
        self.reason="large_pool"
        return self.actor.choose(v,(found[0].finish,))


class AuctionPolicy(Policy):
    def __init__(self):
        self.actor=play.AuctionActor()
