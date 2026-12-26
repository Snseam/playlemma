"""Exact score oracle for PP endings against one remaining card.

The caller supplies the posterior as equally weighted samples, which may
repeat. The result is exact for that empirical distribution, not a guarantee
about how the samples were inferred. Only unsettled points are included.
"""

from bisect import bisect_right
from collections import Counter
from functools import cache

from .engine import DECK, PASS, Hand, Move, legal, remove


def one_card_values(
    hand: Hand, possible: tuple[Hand, ...], target: Move | None = None
) -> dict[Move, float]:
    """Expected additional net score for each first move, then optimal play.

    Against one card, every opponent response ends the game or is a forced
    pass. After a pass on a single, only ranks at most that single survive.
    Thus every reachable belief is a prefix of the same sorted sample list.
    We maximize *after* adding the scores across each indistinguishable group.
    """
    if not 1 <= len(hand) <= 8 or hand != tuple(sorted(hand)):
        raise ValueError("Expected a sorted hand of 1 to 8 cards")
    if not possible or any(len(other) != 1 for other in possible):
        raise ValueError("Expected a nonempty sample of one-card hands")
    ranks = sorted(other[0] for other in possible)
    if target == PASS:
        raise ValueError("Use None for a free lead")
    seen = Counter(hand + (target.cards if target else ()))
    deck = Counter(DECK)
    if not seen <= deck or any(seen[r] >= deck[r] for r in set(ranks)):
        raise ValueError("Cards incompatible with the PP deck")

    @cache
    def best_total(cards: Hand, count: int) -> int:
        return max(total(cards, count, action) for action in legal(cards, 1))

    def total(cards: Hand, count: int, action: Move) -> int:
        # Only the initial response can be a pass. The opponent then leads
        # their final card and collects any pending, uncovered bomb.
        if action == PASS:
            bonus = 10 if target and target.kind == "bomb" else 0
            return -(len(cards) + bonus) * count
        rest = remove(cards, action.cards)
        bonus = 10 if action.kind == "bomb" else 0
        if not rest:
            return (1 + bonus) * count
        stay = bisect_right(ranks, action.rank, 0, count) if action.kind == "single" else count
        # A single that can be beaten loses immediately. All passes lead
        # to the same public history, with the same next choice of action.
        continuation = best_total(rest, stay) if stay else 0
        return bonus * count - len(rest) * (count - stay) + continuation

    return {a: total(hand, len(ranks), a) / len(ranks) for a in legal(hand, 1, target)}
