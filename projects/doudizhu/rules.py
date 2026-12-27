"""DDZ54, call-score edition. Ranks are sorted and suits are interchangeable."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from random import Random

VERSION = "DDZ54-call-v1"
SYMBOLS = (*"3456789", "10", *"JQKA2", "小王", "大王")
SHORT = "3456789TJQKA2XY"
Hand = tuple[int, ...]
DECK = tuple(rank for rank in range(15) for _ in range(4 if rank < 13 else 1))
NAMES = {
    "single": "单张", "pair": "对子", "triple": "三张", "triple_one": "三带一",
    "triple_pair": "三带一对", "straight": "顺子", "pairs": "连对", "plane": "飞机",
    "plane_one": "飞机带单", "plane_pair": "飞机带对", "four_two": "四带两单",
    "four_pairs": "四带两对", "bomb": "炸弹", "rocket": "王炸", "pass": "过牌",
}


def parse(text: str) -> Hand:
    text = "".join(text.upper().split()).replace("10", "T").replace("小王", "X").replace("大王", "Y")
    hand = tuple(sorted(SHORT.index(char) for char in text))
    if not Counter(hand) <= Counter(DECK):
        raise ValueError("超出一副牌的张数")
    return hand


def cards(hand: Hand) -> list[str]:
    return [SYMBOLS[rank] for rank in hand]


def remove(hand: Hand, played: Hand) -> Hand:
    rest = list(hand)
    for card in played:
        rest.remove(card)
    return tuple(rest)


@dataclass(frozen=True, slots=True)
class Move:
    kind: str
    rank: int = -1  # Highest core rank, or the bid.
    cards: Hand = ()

    @property
    def label(self) -> str:
        if self.kind == "bid":
            return f"叫 {self.rank} 分" if self.rank else "不叫"
        return NAMES[self.kind]


PASS = Move("pass")
ROCKET = Move("rocket", 14, (13, 14))
BIDS = tuple(Move("bid", value) for value in range(4))
TRUMPS = ("bomb", "rocket")


def beats(move: Move, target: Move) -> bool:
    if target.kind == "rocket":
        return False
    if move.kind == "rocket" or (move.kind == "bomb" and target.kind != "bomb"):
        return True
    return (move.kind == target.kind and len(move.cards) == len(target.cards)
            and move.rank > target.rank)


def _wings(counts: Counter, body: Hand, kind: str, groups: int, width: int):
    # Single wings may form a pair, never a triple. Pair wings use distinct ranks.
    if len(body) + groups * width > sum(counts.values()):
        return
    pool = [r for r, n in counts.items() if r not in body and n >= width]
    if width == 1 and groups >= 2:
        pool = [r for r in pool for _ in range(min(2, counts[r]))]
    for ranks in dict.fromkeys(combinations(pool, groups)):
        yield Move(kind, body[-1], tuple(sorted(body + ranks * width)))


def _runs(counts: Counter, copies: int, minimum: int):
    for start in counts:
        for end in range(start, 12):  # Ace high, never 2 or a joker.
            if counts[end] < copies:
                break
            if end - start + 1 >= minimum:
                yield tuple(rank for rank in range(start, end + 1) for _ in range(copies))


@lru_cache(maxsize=4096)
def plays(hand: Hand, family: str | None = None) -> tuple[Move, ...]:
    """Leads, optionally restricted to one response family and all trumps."""
    counts = Counter(hand)
    out = []
    for rank, count in counts.items():
        for n, kind in enumerate(("single", "pair", "triple", "bomb"), 1):
            if count >= n and (family is None or family == kind or n == 4):
                out.append(Move(kind, rank, (rank,) * n))
        if count >= 3:
            if family in (None, "triple_one"):
                out.extend(_wings(counts, (rank,) * 3, "triple_one", 1, 1))
            if family in (None, "triple_pair"):
                out.extend(_wings(counts, (rank,) * 3, "triple_pair", 1, 2))
        if count == 4:
            if family in (None, "four_two"):
                out.extend(_wings(counts, (rank,) * 4, "four_two", 2, 1))
            if family in (None, "four_pairs"):
                out.extend(_wings(counts, (rank,) * 4, "four_pairs", 2, 2))
    for kind, copies, minimum in (("straight", 1, 5), ("pairs", 2, 3), ("plane", 3, 2)):
        if (len(hand) < copies * minimum or
                family not in (None, kind) and not (kind == "plane" and family.startswith("plane_"))):
            continue
        for body in _runs(counts, copies, minimum):
            if family in (None, kind):
                out.append(Move(kind, body[-1], body))
            if kind == "plane":
                if family in (None, "plane_one"):
                    out.extend(_wings(counts, body, "plane_one", len(body) // 3, 1))
                if family in (None, "plane_pair"):
                    out.extend(_wings(counts, body, "plane_pair", len(body) // 3, 2))
    if counts[13] and counts[14]:
        out.append(ROCKET)
    return tuple(out)


def legal(hand: Hand, target: Move | None = None) -> tuple[Move, ...]:
    if target is None:
        return plays(hand)
    if target == ROCKET:
        return (PASS,)
    return (PASS, *(m for m in plays(hand, target.kind) if beats(m, target)))


History = tuple[tuple[int, Move], ...]


@dataclass(frozen=True, slots=True)
class View:
    seat: int
    hand: Hand
    counts: tuple[int, ...]
    landlord: int | None
    bottom: Hand
    bid: int
    history: History
    target: Move | None
    leader: int | None
    actions: tuple[Move, ...]

    def allies(self, a: int, b: int) -> bool:
        return (a == self.landlord) == (b == self.landlord)


@dataclass(frozen=True, slots=True)
class State:
    hands: tuple[Hand, ...]
    bottom: Hand
    turn: int | None
    history: History = ()
    bid: int = 0
    bidder: int | None = None
    landlord: int | None = None
    target: Move | None = None
    leader: int | None = None
    winner: int | None = None

    @property
    def public_cards(self) -> Hand:
        return self.bottom if self.landlord is not None else ()

    def actions(self) -> tuple[Move, ...]:
        if self.turn is None:
            return ()
        if self.landlord is None:
            return (BIDS[0], *BIDS[self.bid + 1:])
        return legal(self.hands[self.turn], self.target)

    def actor(self) -> View:
        if self.turn is None:
            raise ValueError("本局已结束")
        return View(self.turn, self.hands[self.turn], tuple(map(len, self.hands)), self.landlord,
                    self.public_cards, self.bid, self.history, self.target, self.leader, self.actions())

    def step(self, index: int) -> "State":
        actions = self.actions()
        if type(index) is not int or not 0 <= index < len(actions):
            raise ValueError("动作编号无效")
        move = actions[index]
        seat = self.turn
        following = (seat + 1) % 3
        history = self.history + ((seat, move),)
        hands = list(self.hands)
        if move.kind == "bid":
            bid = move.rank or self.bid
            bidder = seat if move.rank else self.bidder
            done = bid == 3 or len(history) == 3
            if done and bidder is not None:
                hands[bidder] = tuple(sorted(hands[bidder] + self.bottom))
            return State(tuple(hands), self.bottom, bidder if done else following, history,
                         bid, bidder, bidder if done else None)
        if move == PASS:
            clear = following == self.leader
            return replace(self, turn=following, history=history,
                           target=None if clear else self.target, leader=None if clear else self.leader)
        hands[seat] = remove(hands[seat], move.cards)
        won = not hands[seat]
        return replace(self, hands=tuple(hands), history=history, leader=seat, target=move,
                       turn=None if won else following, winner=seat if won else None)


def deal(seed: int) -> State:
    deck = list(DECK)
    rng = Random(seed)
    rng.shuffle(deck)
    hands = tuple(tuple(sorted(deck[start:start + 17])) for start in (0, 17, 34))
    return State(hands, tuple(sorted(deck[51:])), rng.randrange(3))


def settle(state: State) -> dict:
    if state.turn is not None:
        raise ValueError("本局尚未结束")
    if state.landlord is None:
        return {"scores": [0, 0, 0], "summary": "三家均不叫，流局。各座记 0 分。"}
    landlord_won = state.winner == state.landlord
    turns = Counter(seat for seat, move in state.history if move.cards)
    spring = ""
    if landlord_won and len(turns) == 1:
        spring = "春天"
    elif not landlord_won and turns[state.landlord] == 1:
        spring = "反春天"
    bombs = sum(move.kind in TRUMPS for _, move in state.history)
    multiple = 2 ** (bombs + bool(spring))
    unit = state.bid * multiple
    scores = [unit * (2 if i == state.landlord else -1) * (1 if landlord_won else -1)
              for i in range(3)]
    return {"scores": scores, "summary": (
        f"{'地主' if landlord_won else '农民'}胜，底分 {state.bid}，炸弹或王炸 {bombs} 次，"
        f"{spring or '无春天'}，共 {multiple} 倍。地主计 {scores[state.landlord]:+d} 分，"
        f"每位农民计 {scores[(state.landlord + 1) % 3]:+d} 分。")}
