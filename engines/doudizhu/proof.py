"""A public-information, pure-strategy forced-win test. No sampling of actual hands.

Other seats can choose any move consistent with the public prefix, even passing
when they could beat a play. For a farmer, this also requires success regardless
of what their teammate does. False means 'not guaranteed', never 'certain loss'.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from projects.doudizhu.rules import DECK, PASS, Hand, Move, View, legal, remove


@dataclass(frozen=True, slots=True)
class Position:
    hand: Hand
    pool: Hand
    reserved: Hand  # Remaining lower bound on landlord cards known to the acting farmer.
    counts: tuple[int, ...]
    seat: int
    target: Move | None
    leader: int | None


def position(v: View) -> Position:
    if v.landlord is None:
        raise ValueError("must have a contract")
    pool = Counter(DECK)
    pool.subtract(v.hand)
    required = Counter(v.bottom) if v.landlord != v.seat else Counter()
    for seat, m in v.history:
        pool.subtract(m.cards)
        if seat == v.landlord:
            required.subtract(m.cards)
    reserved = tuple(sorted(required.elements()))
    if min(pool.values()) < 0 or not (+required <= pool) or len(reserved) > v.counts[v.landlord]:
        raise ValueError("inconsistent known cards")
    cards = tuple(pool.elements())
    if len(cards) + len(v.hand) != sum(v.counts):
        raise ValueError("incomplete public record")
    return Position(v.hand, cards, reserved, v.counts, v.seat, v.target, v.leader)


def _release(reserved: Hand, cards: Hand) -> Hand:
    if not reserved:
        return ()
    rest = list(reserved)
    for rank in cards:
        if rank in rest:
            rest.remove(rank)
    return tuple(rest)


def children(p: Position, focus: int, landlord: int):
    """Generate public branches. Seat counts and reserved cards enforce feasibility."""
    who = p.seat
    own = who == focus
    available = p.hand if own else p.pool
    if not own and who != landlord and p.reserved:
        available = remove(available, p.reserved)
    after = (who + 1) % 3
    for move in legal(available, p.target):
        if move == PASS:
            clear = after == p.leader
            yield move, Position(p.hand, p.pool, p.reserved, p.counts, after,
                                 None if clear else p.target, None if clear else p.leader)
            continue
        n = p.counts[who] - len(move.cards)
        if n < 0:
            continue
        required = _release(p.reserved, move.cards) if who == landlord else p.reserved
        if who == landlord and n < len(required):
            continue
        if n == 0:
            yield move, (who == landlord) == (focus == landlord)
            continue
        counts = list(p.counts)
        counts[who] = n
        yield move, Position(remove(p.hand, move.cards) if own else p.hand,
                             p.pool if own else remove(p.pool, move.cards), required,
                             tuple(counts), after, move, who)


class _BudgetExceeded(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Certificate:
    values: tuple[bool | None, ...]
    nodes: int

    @property
    def winners(self):
        return tuple(i for i, val in enumerate(self.values) if val is True)

    @property
    def complete(self):
        return None not in self.values


def solve(v: View, budget: int | None = 1200) -> Certificate:
    """Prove actions separately. Retain only fully established outcomes on cut-off."""
    root = position(v)
    if sum(v.counts) > 16:
        raise ValueError("public endgame solver supports at most 16 remaining cards")
    nodes = 0

    @lru_cache(maxsize=None)
    def guaranteed(p):
        nonlocal nodes
        if isinstance(p, bool):
            return p
        if budget is not None and nodes >= budget:
            raise _BudgetExceeded
        nodes += 1
        branches = children(p, v.seat, v.landlord)
        if p.seat == v.seat:
            return any(guaranteed(t) for _, t in branches)
        return all(guaranteed(t) for _, t in branches)

    outcomes = []
    for move, branch in children(root, v.seat, v.landlord):
        if move != v.actions[len(outcomes)]:
            raise ValueError("different action order")
        try:
            outcomes.append(guaranteed(branch))
        except _BudgetExceeded:
            outcomes.append(None)
    guaranteed.cache_clear()
    if len(outcomes) != len(v.actions):
        raise ValueError("incomplete root action list")
    return Certificate(tuple(outcomes), nodes)


def try_solve(v: View):
    """Keep whole-table play bounded even when a search tree has high branching."""
    if v.landlord is None or len(v.actions) <= 1 or sum(v.counts) > 13:
        return None
    return solve(v, None if sum(v.counts) <= 8 else 550)
