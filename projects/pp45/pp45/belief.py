"""Opponent cards conditional on public legality, without a behavioral model.

Repeated ranks represent distinct physical cards. With complete history the
unseen pool contains the opponent's remaining cards plus 15 out of play.
Voluntary choices have no likelihood weight here, so these samples describe
what is possible under the rules, not a posterior for a particular player.
"""

from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from math import comb
from random import Random

from .engine import DECK, PASS, RANKS, Hand, Move, legal, remove

History = tuple[tuple[int, Move], ...]


def _draw_table(stock, caps, n):
    """Count physical subsets by rank, with upper bounds from earlier passes."""
    ways = [1] + [0] * n
    rows = []
    for r in RANKS:
        choose = [comb(stock[r], k) for k in range(caps[r] + 1)]
        row = [tuple(accumulate(choose[k] * ways[left - k]
                                for k in range(min(caps[r], left) + 1)))
               for left in range(n + 1)]
        ways = [bins[-1] for bins in row]
        rows.append(row)
    return rows


@lru_cache(maxsize=512)
def sample_hands(hand: Hand, opp_n: int, history: History, seat: int,
                 limit: int = 72) -> tuple[Hand, ...]:
    """Sample without replacement within a deal. One-card samples are exact.

    The same view always produces the same samples. A complex forced pass can
    require rejection sampling, so fewer than limit (even zero) may be returned.
    For a one-card opponent, enumerate every eligible physical card regardless
    of a positive limit. Partial histories condition only on the supplied cards.
    """
    if limit <= 0 or not 1 <= opp_n <= 15:
        return ()
    unseen = remove(DECK, hand + tuple(c for _, m in history for c in m.cards))
    stock = Counter(unseen)
    caps = stock.copy()
    checks = []
    later = ()
    ours = len(hand)
    for i in range(len(history) - 1, -1, -1):
        actor, move = history[i]
        if actor == seat:
            ours += len(move.cards)
            continue
        if move == PASS:
            if not i or history[i - 1][0] != seat or history[i - 1][1] == PASS:
                return ()
            target = history[i - 1][1]
            # A pass rules out any legal bomb as well as a higher same-type
            # reply. Reconstruct the hand then, including cards since played.
            for r in RANKS:
                if target.kind == "bomb" and r <= target.rank:
                    continue
                bound = 3
                if r > target.rank and target.kind in ("single", "pair"):
                    bound = len(target.cards) - 1
                caps[r] = min(caps[r], bound - later.count(r))
            if target.kind not in ("single", "pair", "bomb"):
                checks.append((later, ours, target))
        else:
            if ours == 1 and move.kind == "single":
                if later and max(later) > move.rank:
                    return ()
                for r in RANKS:
                    if r > move.rank:
                        caps[r] = min(caps[r], 0)
            later += move.cards

    if any(caps[r] < 0 for r in RANKS) or sum(caps.values()) < opp_n:
        return ()

    def consistent(cards):
        return all(legal(tuple(sorted(cards + extra)), n, target) == (PASS,)
                   for extra, n, target in checks)

    if opp_n == 1:
        return tuple((r,) for r in unseen if caps[r] and consistent((r,)))

    rng = Random(repr((hand, opp_n, history, seat)))
    rows = _draw_table(stock, caps, opp_n)
    samples = []
    for _ in range(limit * 16):
        left = opp_n
        draw = []
        for r, row in zip(reversed(RANKS), reversed(rows)):
            bins = row[left]
            k = bisect_right(bins, rng.randrange(bins[-1]))
            draw.extend([r] * k)
            left -= k
            if not left:
                break
        cards = tuple(reversed(draw))
        if consistent(cards):
            samples.append(cards)
            if len(samples) == limit:
                break
    return tuple(samples)


def answer_rates(hand: Hand, opp_n: int, history: History, seat: int,
                 moves: tuple[Move, ...], limit: int = 72) -> tuple[int, dict[Move, float]]:
    """Chance of any legal reply, including a bomb. No samples means no rates."""
    samples = sample_hands(hand, opp_n, history, seat, limit)
    if not samples:
        return 0, {}
    rates = {}
    families = {}
    for move in moves:
        remaining = len(hand) - len(move.cards)
        if not remaining or move == PASS:
            rates[move] = 0.0
            continue
        # Kicker choices with the same body and length allow the same replies.
        key = move.kind, move.rank, remaining
        if key not in families:
            replies = sum(legal(cards, remaining, move) != (PASS,) for cards in samples)
            families[key] = replies / len(samples)
        rates[move] = families[key]
    return len(samples), rates
