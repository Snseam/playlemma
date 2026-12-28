"""Physical decks and rank-level referees for the two private room variants.

Keep the original 15-card engine and its model archive byte-for-byte unchanged.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from pp45.engine import Move, PASS, State, legal

from . import RULES


@dataclass(frozen=True)
class Variant:
    game: str
    rules: str
    size: int
    policy: str
    codes: tuple[int, ...]  # ordered by comparison rank, then by suit

    @property
    def template(self):
        return self.game + ".standard@1"

    @property
    def dealer(self):
        return f"uniform{len(self.codes)}@1"

    @property
    def scoring(self):
        return dict(effective_bomb_points=10, shutout_extra=self.size)


# A is rank 14, 2 is rank 16. Physical IDs never determine bomb priority.
PP45 = Variant("pp45", RULES, 15, "deep", (*range(9, 52), 3, 8))
PP48 = Variant("pp48", "pp48_v1", 16, "public-16-v1", (*range(9, 53), 1, 2, 3, 8))
VARIANTS = (PP45, PP48)
BY_RULES = {v.rules: v for v in VARIANTS}
BY_TEMPLATE = {v.template: v for v in VARIANTS}
ACES = Move("bomb", (14, 14, 14), 14)


def rank(code):
    """Map a known physical card to the shared comparison scale."""
    if type(code) is not int or code not in PP48.codes:
        raise ValueError("unknown physical card")
    if code <= 3:
        return 14
    return 16 if code == 8 else (code - 1) // 4 + 1


def decode(variant, codes):
    codes = tuple(codes)
    if len(set(codes)) != len(codes) or any(code not in variant.codes for code in codes):
        raise ValueError("duplicate or unavailable physical card")
    return tuple(sorted(map(rank, codes)))


def draw(variant, seed):
    # Rank-major order exactly reproduces the original 45-card seeded shuffle.
    codes = list(variant.codes)
    Random(seed).shuffle(codes)
    n = variant.size
    return tuple(tuple(sorted(codes[i:i+n], key=lambda c: (rank(c), c))) for i in (0, n))


def score_parts(left, bombs, hand_size, bomb_points=10):
    """Seat 0 perspective: remaining cards, shutout increment, secured bombs."""
    remaining = left[1] - left[0]
    extra = remaining if abs(remaining) == hand_size else 0
    return remaining, extra, bomb_points * (bombs[0] - bombs[1])


def next_leader(finisher, hand_no, hands):
    return finisher if hand_no < hands else None


def legal48(hand, opp_n, target=None):
    """Reuse the standard rank grammar, then enforce the two 16-card deltas."""
    if not hand or opp_n <= 0:
        return ()
    if target == ACES:
        return (PASS,)
    # Recompute forced pass after removing four-with-two and the ordinary
    # bare triple interpretation of AAA. Wings and attached triples stay legal.
    moves = [m for m in legal(hand, opp_n, target)
             if m != PASS and not (m.kind == "four" and len(m.cards) == 6)
             and not (m.kind == "triple" and m.cards == ACES.cards)]
    if hand.count(14) == 3:
        moves.append(ACES)
    return tuple(moves) or (PASS,)


class State48(State):
    __slots__ = ()

    @property
    def scores(self):
        if self.winner is None:
            raise ValueError("Game is not over")
        net = sum(score_parts(tuple(map(len, self.hands)), self.bombs, PP48.size))
        return net, -net

    def actions(self):
        return legal48(self.hands[self.turn], len(self.hands[1-self.turn]), self.target)

    def play(self, move):
        # The original transition checks self.actions(), credits only uncovered
        # bombs and returns a base State. Keep our variant on every successor.
        s = super().play(move)
        return State48(s.hands, s.turn, s.target, s.bombs, s.history)


def deal(variant, seed, leader):
    hands = tuple(decode(variant, codes) for codes in draw(variant, seed))
    state = State48 if variant == PP48 else State
    return state(hands, leader)


def project_codes(frame, state, initial):
    """Project only this seat. Equivalent suits are consumed lowest ID first."""
    seat = frame["seat"]
    remaining = defaultdict(list)
    for code in initial:
        remaining[rank(code)].append(code)
    for actor, move in state.history:
        if actor == seat:
            for r in move.cards:
                remaining[r].pop(0)
    frame["view"]["hand_codes"] = [c for group in remaining.values() for c in group]
    if frame["actions"]:
        for action, move in zip(frame["actions"], state.actions(), strict=True):
            action["card_codes"] = [c for r, n in Counter(move.cards).items() for c in remaining[r][:n]]
