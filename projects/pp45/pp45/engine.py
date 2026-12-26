"""Pure rank-based referee for the PP two-player 15-card snapshot (qsai2_pp45_v1).

The simulation uses comparison ranks, never the document's physical card codes.
Hands and move cards are sorted tuples. Both players see the ordered play history,
but a policy must only receive its own hand and the other player's card count.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import Random

Hand = tuple[int, ...]
RANKS = (*range(3, 15), 16)
_SYMBOL = dict(zip(RANKS, "3456789TJQKA2"))
_VALUE = {v: k for k, v in _SYMBOL.items()}
DECK: Hand = tuple(r for r, n in zip(RANKS, (4,) * 10 + (3, 1, 1)) for _ in range(n))
_LIMIT = Counter(DECK)


def parse(text: str) -> Hand:
    """Read comparison ranks, accepting either T or 10 for a ten."""
    symbols = "".join(text.upper().split()).replace("10", "T")
    try:
        hand = tuple(sorted(_VALUE[c] for c in symbols))
    except KeyError as error:
        raise ValueError(f"Unknown rank {error.args[0]!r}") from None
    if not Counter(hand) <= _LIMIT:
        raise ValueError(f"Too many cards of one rank in {text!r}")
    return hand


def show(hand: Hand) -> str:
    return "".join(_SYMBOL[r] for r in hand)


def remove(hand: Hand, cards: Hand) -> Hand:
    """Remove one copy per card, rejecting an unavailable rank or extra copy."""
    rest = list(hand)
    for card in cards:
        rest.remove(card)
    return tuple(rest)


@dataclass(frozen=True, slots=True)
class Move:
    kind: str
    cards: Hand
    rank: int  # Main rank, or the highest main rank of a sequence.


PASS = Move("pass", (), 0)


def _runs(counts: Counter, copies: int, minimum: int):
    """All qualifying consecutive subruns. Rank 2 cannot participate."""
    ranks = [r for r in counts if r < 16 and counts[r] >= copies]
    for start, first in enumerate(ranks):
        for end in range(start + 1, len(ranks)):
            if ranks[end] != first + end - start:
                break
            if end - start + 1 >= minimum:
                yield ranks[start:end + 1]


def _attached(hand: Hand, kind: str, ranks, copies: int, n: int):
    # House convention where the snapshot is silent: wings can repeat ranks,
    # but cannot contain a main rank. A fourth copy may be left in the hand.
    other = tuple(r for r in hand if r not in ranks)
    body = tuple(r for r in ranks for _ in range(copies))
    for wings in dict.fromkeys(combinations(other, n)):
        yield Move(kind, tuple(sorted(body + wings)), ranks[-1])


@lru_cache(maxsize=16384)
def _generate(hand: Hand, kind: str | None) -> tuple[Move, ...]:
    """Generate leads, or just the requested response family plus all bombs."""
    counts = Counter(hand)
    size = len(hand)
    out = []
    for rank, count in counts.items():
        if kind in (None, "single"):
            out.append(Move("single", (rank,), rank))
        if count >= 2 and kind in (None, "pair"):
            out.append(Move("pair", (rank, rank), rank))
        if count >= 3 and kind in (None, "triple"):
            # Three alone or with one kicker is legal only as a finish.
            out.extend(_attached(hand, "triple", (rank,), 3, min(2, size - 3)))
        if count == 4:
            out.append(Move("bomb", (rank,) * 4, rank))
            if kind in (None, "four") and size >= 6:
                # Four with two is legal only with exactly six cards left.
                out.extend(_attached(hand, "four", (rank,), 4, min(3, size - 4)))
    for name, copies, minimum in (("straight", 1, 5), ("pairs", 2, 2), ("plane", 3, 2)):
        if kind not in (None, name) or size < copies * minimum:
            continue
        for run in _runs(counts, copies, minimum):
            if name == "plane":
                wings = min(2 * len(run), size - 3 * len(run))
                out.extend(_attached(hand, name, run, 3, wings))
            else:
                cards = tuple(r for r in run for _ in range(copies))
                out.append(Move(name, cards, run[-1]))
    # A finishing plane can also be read as a shorter plane with extra wings.
    return tuple(dict.fromkeys(out)) if kind in (None, "plane") else tuple(out)


def plays(hand: Hand) -> tuple[Move, ...]:
    """All possible leads before the report-single restriction."""
    return _generate(hand, None)


def _beats(move: Move, target: Move) -> bool:
    if move.kind == "bomb":
        return target.kind != "bomb" or move.rank > target.rank
    if (move.kind != target.kind or len(move.cards) != len(target.cards)
            or move.rank <= target.rank):
        return False
    if move.kind == "plane":
        # A live target was not a finish, hence has exactly five cards per
        # group. Verify that the candidate admits that many body triples.
        groups, remainder = divmod(len(target.cards), 5)
        return not remainder and groups >= 2 and all(
            move.cards.count(move.rank - i) == 3 for i in range(groups)
        )
    return True


def legal(hand: Hand, opp_n: int, target: Move | None = None) -> tuple[Move, ...]:
    """All legal rank actions. Pass is forced exactly when no reply exists."""
    if not hand or opp_n <= 0:
        return ()
    if target is None and opp_n > 1:
        return plays(hand)
    candidates = _generate(hand, target.kind if target else None)
    options = tuple(
        m for m in candidates
        if (opp_n != 1 or m.kind != "single" or m.rank == hand[-1])
        and (target is None or _beats(m, target))
    )
    return options or (PASS,)


@dataclass(frozen=True, slots=True)
class State:
    hands: tuple[Hand, Hand]
    turn: int = 0
    target: Move | None = None
    bombs: tuple[int, int] = (0, 0)  # Secured bonuses, excluding any pending bomb.
    history: tuple[tuple[int, Move], ...] = ()

    @property
    def winner(self) -> int | None:
        if not self.hands[0]:
            return 0
        if not self.hands[1]:
            return 1
        return None

    @property
    def scores(self) -> tuple[int, int]:
        winner = self.winner
        if winner is None:
            raise ValueError("Game is not over")
        remaining = len(self.hands[1 - winner])
        base = 30 if remaining == 15 else remaining
        net = (base if winner == 0 else -base) + 10 * (self.bombs[0] - self.bombs[1])
        return net, -net

    def actions(self) -> tuple[Move, ...]:
        return legal(self.hands[self.turn], len(self.hands[1 - self.turn]), self.target)

    def play(self, move: Move) -> "State":
        if move not in self.actions():
            raise ValueError(f"Illegal move {move!r}")
        player = self.turn
        other = 1 - player
        hands = list(self.hands)
        bombs = list(self.bombs)
        if move == PASS:
            if self.target.kind == "bomb":
                bombs[other] += 1
            target = None
        else:
            hands[player] = remove(hands[player], move.cards)
            # A covered bomb is never credited. A bomb going out is final.
            if move.kind == "bomb" and not hands[player]:
                bombs[player] += 1
            target = move if hands[player] else None
        return State(tuple(hands), other, target, tuple(bombs), self.history + ((player, move),))


def deal(seed: int) -> State:
    rng = Random(seed)
    deck = list(DECK)
    rng.shuffle(deck)
    hands = tuple(sorted(deck[:15])), tuple(sorted(deck[15:30]))
    return State(hands, rng.randrange(2))
