"""Immutable single deals and an optional series with automatic public tribute."""
from dataclasses import dataclass, replace
from random import Random

from .cards import BIG, DECK, PASS, Hand, Move, legal, power, wild

RULES = "GD108-v1"
History = tuple[tuple[int, Move], ...]


@dataclass(frozen=True, slots=True)
class Tribute:
    giver: int
    receiver: int
    card: int
    returned: int


@dataclass(frozen=True, slots=True)
class Observation:
    seat: int
    hand: Hand
    counts: tuple[int, ...]
    level: int
    target: Move | None
    leader: int | None
    order: tuple[int, ...]
    history: History
    tribute: tuple[Tribute, ...]
    resisted: bool
    moves: tuple[Move, ...]


def _next(hands, seat: int) -> int:
    return next((seat + i) % 4 for i in range(1, 5) if hands[(seat + i) % 4])


@dataclass(frozen=True, slots=True)
class State:
    hands: tuple[Hand, ...]
    turn: int | None
    level: int = 2
    levels: tuple[int, int] = (2, 2)
    target: Move | None = None
    leader: int | None = None
    passes: int = 0
    order: tuple[int, ...] = ()
    history: History = ()
    tribute: tuple[Tribute, ...] = ()
    resisted: bool = False

    def actions(self) -> tuple[Move, ...]:
        return () if self.turn is None else legal(self.hands[self.turn], self.level, self.target)

    def observe(self) -> Observation:
        if self.turn is None:
            raise ValueError("本副已结束")
        return Observation(self.turn, self.hands[self.turn], tuple(map(len, self.hands)),
                           self.level, self.target, self.leader, self.order, self.history,
                           self.tribute, self.resisted, self.actions())

    def play(self, index: int) -> "State":
        moves = self.actions()
        if type(index) is not int or not 0 <= index < len(moves):
            raise ValueError("非法动作序号")
        move = moves[index]
        seat = self.turn
        history = self.history + ((seat, move),)
        if move == PASS:
            # An empty leader gets no turn; ALL live seats must pass in that case.
            passes = self.passes + 1
            if passes == sum(bool(h) for h in self.hands) - bool(self.hands[self.leader]):
                first = self.leader
                if not self.hands[first]:
                    mate = first ^ 2
                    first = mate if self.hands[mate] else _next(self.hands, first)
                return replace(self, turn=first, target=None, leader=None,
                               passes=0, history=history)
            return replace(self, turn=_next(self.hands, seat), passes=passes, history=history)

        hands = list(self.hands)
        left = list(hands[seat])
        for c in move.cards:
            left.remove(c)
        hands[seat] = tuple(left)
        order = self.order if left else self.order + (seat,)
        turn = _next(hands, seat)
        if len(order) == 3:
            order += (turn,)
            turn = None
        return replace(self, hands=tuple(hands), turn=turn, leader=seat, target=move,
                       passes=0, order=order, history=history)

    @property
    def steps(self) -> int:
        if self.turn is not None:
            raise ValueError("本副尚未结束")
        return 4 - self.order.index(self.order[0] ^ 2)

    @property
    def scores(self) -> tuple[int, ...]:
        steps = self.steps
        team = self.order[0] % 2
        return tuple(steps if seat % 2 == team else -steps for seat in range(4))

    @property
    def next_levels(self) -> tuple[int, int]:
        steps = self.steps
        levels = list(self.levels)
        team = self.order[0] % 2
        levels[team] = min(14, levels[team] + steps)
        return tuple(levels)

    @property
    def passed_ace(self) -> bool:
        return self.steps >= 2 and self.levels[self.order[0] % 2] == 14 and self.level == 14


def deal(seed: int, level: int = 2) -> State:
    if not 2 <= level <= 14:
        raise ValueError("级牌应为 2 到 A")
    rng = Random(seed)
    deck = list(DECK)
    rng.shuffle(deck)
    return State(tuple(tuple(sorted(deck[i:i+27])) for i in range(0, 108, 27)),
                 rng.randrange(4), level, (level, level))


def _tribute(fresh: State, order: tuple[int, ...]) -> State:
    first = order[0]
    double = order[1] == first ^ 2
    givers = list(order[2:] if double else order[3:])
    if sum(fresh.hands[s].count(BIG) for s in givers) == 2:
        return replace(fresh, turn=first, resisted=True)

    heart = wild(fresh.level)

    def value(c):
        return power(c // 4, fresh.level)

    # Stable suit tie-break within one hand; on an equal double tribute the
    # clockwise neighbour of the winner pays the winner and opens.
    tribute = {s: max((c for c in fresh.hands[s] if c != heart), key=value) for s in givers}
    givers.sort(key=lambda s: (-value(tribute[s]), (s - first) % 4))
    hands = [list(h) for h in fresh.hands]
    events = []
    for giver, receiver in zip(givers, order):
        # Return from the receiver's original hand. The received card cannot
        # immediately travel back, even if the highest tribute was only a ten.
        options = [c for c in hands[receiver] if c != heart]
        low = [c for c in options if c // 4 <= 10]
        returned = min(low or options, key=value)
        card = tribute[giver]
        hands[giver].remove(card)
        hands[receiver].remove(returned)
        hands[giver].append(returned)
        hands[receiver].append(card)
        events.append(Tribute(giver, receiver, card, returned))
    return replace(fresh, hands=tuple(tuple(sorted(h)) for h in hands), turn=givers[0],
                   tribute=tuple(events))


def next_deal(previous: State, seed: int) -> State:
    """Continue the same teams; both levels survive changes of the winning side."""
    if previous.passed_ace:
        raise ValueError("已过 A，本场结束")
    levels = previous.next_levels
    fresh = deal(seed, levels[previous.order[0] % 2])
    return _tribute(replace(fresh, levels=levels), previous.order)
