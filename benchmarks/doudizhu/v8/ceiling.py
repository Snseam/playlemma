"""V8.2. Require a proved points ceiling before forcing a win over the base policy."""
from collections import Counter

from benchmarks.doudizhu import v7
from benchmarks.doudizhu.v8 import guarded, play
from engines.doudizhu.proof import position
from projects.doudizhu.rules import PASS, TRUMPS, legal, remove


def trumps(pool, largest):
    counts = Counter(pool)
    return (sum(n == 4 for n in counts.values()) if largest >= 4 else 0) + int(
        largest >= 2 and counts[13] and counts[14])


def handoff(v, unseen):
    """The next farmer's entire hand is publicly fixed and can finish with a trump."""
    next_seat = (v.seat+1)%3
    if (v.seat == v.landlord or next_seat == v.landlord or v.target is None
            or v.counts[next_seat] not in (2,4)
            or len(unseen.reserved) != v.counts[v.landlord]):
        return False
    partner = remove(unseen.pool,unseen.reserved)
    target = None if next_seat == v.leader else v.target
    return any(m.kind in TRUMPS and m.cards == partner for m in legal(partner,target))


def constraints(v, cropped=False):
    allowed, reason = v7.lines(v,cropped)
    if reason not in ("finish","locked_multiplier"):
        return allowed,reason
    move = v.actions[allowed[0]]
    if reason == "finish" and move.kind in TRUMPS:
        # Against a single trump in hand, splitting it cannot create another
        # own multiplier. Also ensures a transmitted trump is taken immediately.
        return allowed,reason
    unseen = position(v)
    if reason == "finish" and handoff(v,unseen):
        return (v.actions.index(PASS),),"handoff"
    largest = max(n for i,n in enumerate(v.counts) if i != v.seat)
    if trumps(unseen.pool,largest) or (reason == "finish" and trumps(v.hand,len(v.hand))):
        # Extra doubles are only possible, not promised. Preserve the base
        # model's own risk assessment; do not let the advisor break ties here.
        return None,"defer"
    return allowed,reason


class Policy(guarded.Policy):
    def choose(self,v,cropped=False):
        if v.landlord is None:
            self.reason = "auction"
            return self.actor.choose(v)
        allowed, self.reason = constraints(v,cropped)
        self.actor.review = v if self.reason=="network" and 1<len(v.actions)<=32 else None
        self.actor.changed = False
        index = self.actor.choose(v,allowed)
        if self.actor.changed:
            self.actor.overridden = True
            self.reason = "win_advisor"
        return index


class AuctionPolicy(Policy):
    def __init__(self):
        self.actor = play.AuctionActor()
