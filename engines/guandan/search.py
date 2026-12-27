"""Exact minimum number of leads for a fixed hand with uninterrupted initiative."""
from collections import defaultdict

from projects.guandan.cards import Hand, legal


class LeadSearch:
    """Build the legal subsets once. Suit and duplicate counts survive each move."""

    def __init__(self, hand: Hand, level: int):
        self.cost = {(): 0}
        self.by_face = defaultdict(list)
        for move in legal(hand, level):
            if move.cards not in self.cost:
                self.cost[move.cards] = 1
                for face in set(move.cards):
                    self.by_face[face].append(move.cards)
        for pool in self.by_face.values():
            pool.sort(key=len, reverse=True)

    def minimum(self, hand: Hand) -> int:
        if hand in self.cost:
            return self.cost[hand]
        # The first card must be used in some group. Groups commute under
        # uninterrupted initiative, so search only partitions containing it.
        best = len(hand)
        for cards in self.by_face[hand[0]]:
            if len(cards) >= len(hand):
                continue
            remaining = list(hand)
            try:
                for face in cards:
                    remaining.remove(face)
            except ValueError:
                continue
            best = min(best, 1 + self.minimum(tuple(remaining)))
            if best == 2:  # A one-move finish would have hit self.cost above.
                break
        self.cost[hand] = best
        return best

    def after(self, hand: Hand, cards: Hand) -> int:
        left = list(hand)
        for c in cards:
            left.remove(c)
        return self.minimum(tuple(left))
