"""Keep all V8.3 play unless responding to an enemy with an intact trump in hand."""
from collections import Counter

from benchmarks.doudizhu.v8 import certified
from benchmarks.doudizhu.v8.v85 import policy as broad


def holds(hand):
    return (13 in hand and 14 in hand) or 4 in Counter(hand).values()


def window(v):
    return broad.context(v)=="opponent" and 1<len(v.actions)<=32 and holds(v.hand)


class AuctionPolicy(broad.AuctionPolicy):
    def choose(self,v,cropped=False):
        if window(v):
            return super().choose(v,cropped)
        return certified.AuctionPolicy.choose(self,v,cropped)
