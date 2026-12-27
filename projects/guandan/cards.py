"""GD108. Equal copies of a face are indistinguishable, suits are not."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

Hand = tuple[int, ...]
SUITS = "♠♥♣♦"
RANKS = ("", "", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "小王", "大王")
# Rank = face // 4, suit = face % 4. Jokers have one face per colour.
SMALL, BIG = 60, 64
DECK = (*range(8, 60), SMALL, BIG) * 2
FACES = {c: SUITS[c % 4] + RANKS[c // 4] if c < SMALL else RANKS[c // 4] for c in DECK}
CODES = {name: c for c, name in FACES.items()}
KINDS = {
    "single": "单张", "pair": "对子", "triple": "三张", "house": "三带二",
    "straight": "顺子", "pairs": "三连对", "triples": "钢板",
    "bomb": "炸弹", "flush": "同花顺", "kings": "四王炸", "pass": "过牌",
}
BOMBS = ("bomb", "flush", "kings")
# Each sequence can have an ace at the low or high end, never wrap through it.
RUNS = {
    kind: (copies, tuple(tuple(14 if i == 1 else i for i in range(end - length + 1, end + 1))
                         for end in range(length, 15)))
    for kind, copies, length in (("straight", 1, 5), ("pairs", 2, 3), ("triples", 3, 2))
}


def parse(faces: str) -> Hand:
    cards = tuple(sorted(CODES[c] for c in faces.split()))
    if any(cards[i] == cards[i - 2] for i in range(2, len(cards))):
        raise ValueError("A face occurs at most twice")
    return cards


def show(cards: Hand) -> list[str]:
    return [FACES[c] for c in cards]


def wild(level: int) -> int:
    return 4 * level + 1


def power(rank: int, level: int) -> int:
    """Only non-sequences promote the level. Kings still outrank it."""
    return rank + 1 if rank > 14 else 15 if rank == level else rank


@dataclass(frozen=True, slots=True)
class Move:
    kind: str
    cards: Hand
    rank: int = 0  # Declared rank, or natural HIGH end of the run
    pair: int = 0  # Pair declaration of a full house, irrelevant to comparison

    def label(self) -> str:
        name = KINDS[self.kind]
        if self.kind in ("pass", "kings"):
            return name
        rank = RANKS[self.rank]
        if self.kind == "house":
            return f"三张{rank}带一对{RANKS[self.pair]}"
        if self.kind in RUNS or self.kind == "flush":
            return f"{name}（到{rank}）"
        if self.kind == "bomb":
            return f"{len(self.cards)}张{rank}炸弹"
        return name + rank

    def strength(self, level: int) -> tuple[int, int]:
        # All ordinary moves have tier zero, but only the same kind can answer.
        if self.kind == "kings":
            return 12, 0
        if self.kind == "flush":
            return 6, self.rank
        if self.kind == "bomb":
            n = len(self.cards)
            return n + (n >= 6), power(self.rank, level)
        return 0, self.rank if self.kind in RUNS else power(self.rank, level)


PASS = Move("pass", ())


def beats(move: Move, target: Move, level: int) -> bool:
    return (move.kind == target.kind or move.kind in BOMBS) and (
        move.strength(level) > target.strength(level)
    )


@lru_cache(maxsize=1024)
def _groups(natural: Hand, n: int, n_wild: int, heart: int) -> tuple[Hand, ...]:
    """All suit multisets realizing n copies of a rank, including voluntary wilds."""
    if len(natural) + n_wild < n:
        return ()
    return tuple(
        cards + (heart,) * used
        for used in range(max(0, n - len(natural)), min(n, n_wild) + 1)
        for cards in dict.fromkeys(combinations(natural, n - used))
    )


def _runs(kind, groups, n_wild, heart, wanted):
    copies, runs = RUNS[kind]
    for ranks in runs:
        pools = [groups.get((r, copies), ()) for r in ranks]
        if not all(pools):
            continue
        for parts in product(*pools):
            if n_wild and sum(part.count(heart) for part in parts) > n_wild:
                continue
            cards = tuple(sorted(c for part in parts for c in part))
            if kind != "straight":
                yield Move(kind, cards, ranks[-1])
                continue
            suits = {c % 4 for c in cards if c != heart}
            # A wild can declare an off-suit or a suited five. A natural
            # straight flush always plays as a bomb in this ruleset.
            if len(suits) == 1:
                yield Move("flush", cards, ranks[-1])
                if heart not in cards:
                    continue
            if wanted in (None, "straight"):
                yield Move(kind, cards, ranks[-1])


@lru_cache(maxsize=128)
def _generate(hand: Hand, level: int, wanted: str | None) -> tuple[Move, ...]:
    heart = wild(level)
    n_wild = hand.count(heart)
    natural = [[] for _ in RANKS]
    for c in hand:
        if c != heart:
            natural[c // 4].append(c)

    moves = []
    if wanted in (None, "single"):
        moves.extend(Move("single", (c,), c // 4) for c in dict.fromkeys(hand))
    groups = {}
    for rank in range(2, 17):
        cards = tuple(natural[rank])
        nw = n_wild if rank < 15 else 0
        available = len(cards) + nw
        if not available:
            continue
        for n in range(1, min(available, 3) + 1):
            groups[rank, n] = _groups(cards, n, nw, heart)
        for n in range(4, available + 1):
            moves.extend(Move("bomb", tuple(sorted(part)), rank)
                         for part in _groups(cards, n, nw, heart))
        for n, kind in ((2, "pair"), (3, "triple")):
            if wanted in (None, kind):
                moves.extend(Move(kind, tuple(sorted(part)), rank)
                             for part in groups.get((rank, n), ()))
    if len(natural[15]) == len(natural[16]) == 2:
        moves.append(Move("kings", (SMALL, SMALL, BIG, BIG)))
    if len(hand) >= 5 and wanted in (None, "house"):
        pairs = [(r, part) for (r, n), pool in groups.items() if n == 2 for part in pool]
        for (rank, n), triples in groups.items():
            if n != 3:
                continue
            for triple in triples:
                left = n_wild - triple.count(heart)
                for r, pair in pairs:
                    if rank != r and (not n_wild or pair.count(heart) <= left):
                        moves.append(Move("house", tuple(sorted(triple + pair)), rank, r))
    if len(hand) >= 5:
        moves.extend(_runs("straight", groups, n_wild, heart, wanted))
    if len(hand) >= 6:
        for kind in ("pairs", "triples"):
            if wanted in (None, kind):
                moves.extend(_runs(kind, groups, n_wild, heart, wanted))
    return tuple(moves)


@lru_cache(maxsize=64)
def legal(hand: Hand, level: int, target: Move | None = None) -> tuple[Move, ...]:
    """Enumerate every declaration; passing is optional only when following."""
    if not hand:
        return ()
    if target is None:
        return _generate(hand, level, None)
    if target.kind == "kings":
        return (PASS,)
    return (PASS, *(m for m in _generate(hand, level, target.kind) if beats(m, target, level)))
