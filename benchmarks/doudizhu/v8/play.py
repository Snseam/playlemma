"""Offline V8.1. The registered matches use --fixed. bid123 is an additional play mode."""
from benchmarks.doudizhu import v7_bid, v7_play
from benchmarks.doudizhu.v8 import guarded


class AuctionActor(v7_bid.BidActor, guarded.Guarded):
    # BidActor sets public bid fields before Guarded reviews a play. Bids are never reviewed.
    review = None


class AuctionPolicy(v7_bid.BidPolicy, guarded.Policy):
    def __init__(self):
        self.actor = AuctionActor()


if __name__ == "__main__":
    v7_play.main(guarded.Policy, AuctionPolicy, __doc__)
