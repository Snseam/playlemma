"""Deterministic 16-card practice baseline. No native 15-card model calls."""
from collections import Counter

from pp45.engine import remove
from pp45.player import View

from .room_cards import legal48


def choose48(view: View) -> int:
    """Prefer a finish, then a two-lead plan, keeping high bombs intact.

    This scores the private hand and public legal actions only. It assumes a
    future free lead for move ordering, not that an opponent must pass.
    """
    if not isinstance(view, View) or not view.actions:
        raise ValueError("expected a nonterminal public view")
    if len(view.actions) == 1:
        return 0
    counts = Counter(view.hand)
    bombs = {r for r, n in counts.items() if n == 4 or (r == 14 and n == 3)}

    def cost(i):
        move = view.actions[i]
        rest = remove(view.hand, move.cards)
        if not rest:
            return (0, move.kind != "bomb")
        split = move.kind != "bomb" and bool(bombs.intersection(move.cards))
        groups = Counter(rest)
        # Look one free lead ahead for short remainders. No hidden-card sampling.
        close = len(rest) <= 8 and any(len(m.cards) == len(rest) for m in legal48(rest, view.opp_n))
        return (1 if close else 2, split, len(groups), len(rest), move.rank)

    return min(range(len(view.actions)), key=cost)
