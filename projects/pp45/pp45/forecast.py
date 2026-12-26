"""Score hints for Codex, never a replacement for a live decision.

Each candidate faces the same sampled opponents and simple rollout styles.
The continuation for each seat uses its own hand and public information only.
"""
from functools import lru_cache

from .belief import sample_hands
from .engine import PASS, Hand, Move, legal, remove
from .features import min_leads
from .oracle import one_card_values
from .player import View


@lru_cache(maxsize=50000)
def _continue(hand: Hand, count: int, target: Move | None, style: int) -> Move:
    moves = legal(hand, count, target)
    if len(moves) == 1:
        return moves[0]
    bombs = [m for m in moves if m.kind == "bomb"]
    if bombs and (len(hand) <= 7 or count <= 3 or target and target.kind == "bomb"):
        return max(bombs, key=lambda m: m.rank)
    for m in moves:
        if m.cards == hand:
            return m

    def value(m):
        if m.kind == "bomb":
            return 13 if target is None or count <= 5 else (5 if style else 0)
        rest = remove(hand, m.cards)
        broken = sum(hand.count(r) == 4 for r in set(m.cards))
        lost = sum((r >= 13) * (r-11) for r in m.cards)
        spill = sum(1 for r in set(m.cards) if rest.count(r) == 1 and hand.count(r) >= 2)
        soon = len(rest) <= 7 and min_leads(rest) == 1
        # Favor groups and save control cards, except to stop a runout.
        urgent = count <= 3 or soon
        v = (1.4 if style else 1.05)*len(m.cards) - 12*broken - 1.3*spill
        v -= (0.12 if style else 0.32)*lost
        if len(hand) <= 7:
            v -= 2.3*min_leads(rest)
        if target is None:
            v += 4 * (len(m.cards) > count) + (0.5 if soon else -0.12)*m.rank
        else:
            v += (0.45 if urgent else -0.28)*m.rank
        return v + 4 * soon

    return max(moves, key=value)


@lru_cache(maxsize=80000)
def _rollout(ours: Hand, theirs: Hand, target: Move | None, style: int) -> int:
    # Perspective switches after each action. Bonus is booked only at a pass
    # or when the bomber goes out. Earlier banked bonuses are constant.
    m = _continue(ours, len(theirs), target, style)
    if m == PASS:
        return -(10 if target.kind == "bomb" else 0) - _rollout(theirs, ours, None, style)
    rest = remove(ours, m.cards)
    if not rest:
        return (30 if len(theirs) == 15 else len(theirs)) + 10*(m.kind == "bomb")
    return -_rollout(theirs, rest, m, style)


def estimates(v: View) -> tuple[str, dict[Move, float]]:
    hands = sample_hands(v.hand, v.opp_n, v.history, v.seat, limit=48)
    if not hands:
        return "无有效样本，省略估分", {}
    if v.opp_n == 1 and len(v.hand) <= 8:
        return "报单精算", one_card_values(v.hand, hands, v.target)
    out = {}
    for move in v.actions:
        if move == PASS:
            raise ValueError("A forced pass requires no model estimate")
        rest = remove(v.hand, move.cards)
        if not rest:
            out[move] = (30 if v.opp_n == 15 else v.opp_n) + 10*(move.kind == "bomb")
        else:
            out[move] = -sum(_rollout(h, rest, move, i%2)
                             for i,h in enumerate(hands)) / len(hands)
    return f"推演{len(hands)}次", out
