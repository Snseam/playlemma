"""Separate HyperDou-Net bid123 mode for offline play; not part of the pure-play league."""
import numpy as np

from benchmarks.doudizhu import hyper, v7


def public_bids(v):
    first = v.history[0][0] if v.history else v.seat
    top = 3 if v.landlord is None else (v.landlord-first) % 3
    seat = (v.seat-first) % 3
    calls = [m.rank+1 for _, m in v.history if m.kind == "bid"]
    return top, seat, calls, v.bid


def opening(v):
    if v.landlord is not None or v.bottom:
        raise ValueError("the contract is already known")
    local = np.zeros((15, 8), dtype=np.int32)
    local[:, 0] = np.bincount(v.hand, minlength=15)
    local[:, 4] = 5  # Unknown bottom, distinct from zero publicly revealed cards of a rank.
    local[:, 7] = 4 - local[:, 0]
    local[13:, 7] -= 3
    glob = np.zeros(30, dtype=np.int32)
    glob[5] = 3
    glob[14:17] = [v.counts[(i + v.seat) % 3] for i in range(3)]
    glob[24:26] = 2, 15
    return local, glob


class BidActor(hyper.Actor):
    def step(self, local, glob, pos):
        landlord, seat, calls, high = self.fields
        glob[0] = 1
        glob[3:5] = landlord, seat
        glob[6:9] = calls + [0]*(3-len(calls))
        glob[9] = high
        glob[13] = min(glob[20], 5) + int(high >= 2)
        return super().step(local, glob, pos + len(calls))

    def choose(self, v, allowed=None):
        self.fields = public_bids(v)
        if v.landlord is not None:
            return super().choose(v, allowed)
        if self.seat is not None:
            raise ValueError("reused auction cache")
        self.seat = v.seat
        scores = self.step(*opening(v), 0)
        values = [scores[125+m.rank] for m in v.actions]
        raw = int(np.argmax(values))
        choice = raw if allowed is None else max(allowed, key=values.__getitem__)
        self.overridden = raw != choice
        return choice


class BidPolicy(v7.Policy):
    def __init__(self):
        self.actor = BidActor()

    def choose(self, v, cropped=False):
        if v.landlord is None:
            self.reason = "auction"
            return self.actor.choose(v)
        return super().choose(v, cropped)
