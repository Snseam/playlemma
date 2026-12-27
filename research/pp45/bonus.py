"""PP45 one-card endings. Change the effective bomb bonus without another search."""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
import sys

_ARCHIVE = str(Path(__file__).resolve().parents[2] / "projects/pp45")
if _ARCHIVE not in sys.path:
    sys.path.insert(0, _ARCHIVE)
from pp45.belief import sample_hands
from pp45.engine import PASS, legal, remove
from pp45.player import View


@dataclass(frozen=True)
class BonusPolicy:
    # Per first move, keep (ordinary points, net bombs, wins) summed over worlds.
    routes: tuple[tuple[tuple[int, int, int], ...], ...]
    worlds: int

    def evaluate(self, bonus: int) -> tuple[int, tuple[Fraction, ...]]:
        """Return the chosen index and all net values in the original View order."""
        if type(bonus) is not int or bonus < 0:
            raise ValueError("Expected nonnegative integer points per effective bomb")
        scores = [max((base + bonus * bombs, wins) for base, bombs, wins in paths)
                  for paths in self.routes]
        # Break net ties by wins, then by the first legal move, as in the academy.
        choice = scores.index(max(scores))
        return choice, tuple(Fraction(points, self.worlds) for points, _ in scores)


def prepare(view: View) -> BonusPolicy:
    """Only the linear settlement weight may vary. All PP45 play rules stay fixed."""
    if (view.opp_n != 1 or not 1 <= len(view.hand) <= 8 or view.target == PASS
            or view.actions != legal(view.hand, 1, view.target)):
        raise ValueError("Expected an unmodified PP45 one-card ending with 1–8 cards")
    ranks = sorted(h[0] for h in sample_hands(view.hand, 1, view.history, view.seat))
    if not ranks:
        raise ValueError("No compatible opponent card")

    @cache
    def continuations(hand, n):
        # A common plan after a forced pass. At equal bomb counts only the
        # highest ordinary score (then wins) can be optimal for any bonus.
        best = {}
        for move in legal(hand, 1):
            for base, bombs, wins in routes(hand, n, move):
                if bombs not in best or (base, wins) > best[bombs]:
                    best[bombs] = (base, wins)
        return tuple((base, bombs, wins) for bombs, (base, wins) in best.items())

    def routes(hand, n, move):
        if move == PASS:
            pending = view.target.kind == "bomb"
            return ((-len(hand) * n, -n if pending else 0, 0),)
        rest = remove(hand, move.cards)
        bombs = n if move.kind == "bomb" else 0
        if not rest:
            return ((n, bombs, n),)
        # Against a single, higher cards win immediately. Every other world
        # returns the lead with the same visible history and the same hand.
        stay = bisect_right(ranks, move.rank, 0, n) if move.kind == "single" else n
        loss = len(rest) * (n - stay)
        if not stay:
            return ((-loss, bombs, 0),)
        return tuple((base - loss, bombs + future, wins)
                     for base, future, wins in continuations(rest, stay))

    return BonusPolicy(tuple(routes(view.hand, len(ranks), a) for a in view.actions), len(ranks))
