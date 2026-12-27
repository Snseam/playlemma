"""Public endgame re-deals. A farmer team chooses a joint plan before receiving cards.

Each plan is a pair of local policies. They have one objective but never see
one another's private hands. The landlord chooses a separate local policy.
The payoff is landlord win probability, without score multipliers.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import lcm

from projects.doudizhu.rules import DECK, Hand, History, Move, State, View, remove
from research.doudizhu.minimax import matrix_game, maximize


@dataclass(frozen=True)
class Public:
    counts: tuple[int, ...]
    bottom: Hand
    landlord: int
    turn: int
    bid: int
    history: History
    target: Move | None
    leader: int | None

    @classmethod
    def observe(cls, v: View):
        if v.landlord is None or sum(v.counts) > 6:
            raise ValueError("requires a contract and at most six cards")
        return cls(v.counts, v.bottom, v.landlord, v.seat, v.bid, v.history, v.target, v.leader)

    def pool(self):
        left = remove(DECK, tuple(r for _, move in self.history for r in move.cards))
        played = Counter(r for s, m in self.history if s == self.landlord for r in m.cards)
        locked = tuple(sorted((Counter(self.bottom) - played).elements()))
        if len(left) != sum(self.counts) or len(locked) > self.counts[self.landlord]:
            raise ValueError("inconsistent public cards")
        return left, locked

    def deals(self):
        """Retain the public lower bound on bottom cards. Re-deal all other cards."""
        left, locked = self.pool()
        free = remove(left, locked)
        a, b = (s for s in range(3) if s != self.landlord)
        for first, n in Counter(combinations(free, self.counts[a])).items():
            rest = remove(free, first)
            for second, k in Counter(combinations(rest, self.counts[b])).items():
                hands = [(), (), ()]
                hands[a], hands[b] = first, second
                hands[self.landlord] = remove(left, first + second)
                yield (State(tuple(hands), self.bottom, self.turn, self.history, self.bid,
                             self.landlord, self.landlord, self.target, self.leader), n * k)


def consistent(plan, terms):
    return all(plan[i] == a for i, a in terms)


class Game:
    """A compressed normal form. Team 0 maximizes, team 1 minimizes landlord wins."""

    def __init__(self, public, *, prune=True):
        self.decisions = ({}, {})
        self.paths = (Counter(), Counter())
        self.mass = self.worlds = 0

        def walk(state, choices):
            if state.turn is None:
                self.paths[int(state.winner != state.landlord)][choices] += weight
                return
            v = state.actor()
            # Immediate wins weakly dominate every alternative for win credit.
            # This reduction would not be valid for a points objective.
            if prune:
                for i, m in enumerate(v.actions):
                    if len(m.cards) == len(v.hand):
                        walk(state.step(i), choices)
                        return
            if len(v.actions) == 1:
                walk(state.step(0), choices)
                return
            side = int(v.seat != v.landlord)
            decision = self.decisions[side]
            j = decision.setdefault(v, len(decision))
            for i in range(len(v.actions)):
                path = list(choices)
                path[side] += ((j, i),)
                walk(state.step(i), tuple(path))

        for state, weight in public.deals():
            self.mass += weight
            self.worlds += 1
            walk(state, ((), ()))
        self.sizes = tuple(tuple(len(v.actions) for v in team) for team in self.decisions)

    def payoff(self, landlord, farmers):
        return sum(weight for (l, f), weight in self.paths[0].items()
                   if consistent(landlord, l) and consistent(farmers, f))

    def response(self, side, against):
        """Exact best response to the other team's mixed plan, in units of deal mass."""
        if (sum(against.values()) != 1 or any(p < 0 for p in against.values()) or
                any(len(plan) != len(self.sizes[1 - side]) or any(
                    not 0 <= a < n for a, n in zip(plan, self.sizes[1 - side]))
                    for plan in against)):
            raise ValueError("invalid opponent strategy")
        scale = lcm(*(p.denominator for p in against.values()))
        weights = [(plan, int(p * scale)) for plan, p in against.items() if p]
        clauses = Counter()
        for paths, mass in self.paths[side].items():
            live = sum(w for plan, w in weights if consistent(plan, paths[1 - side]))
            if live:
                clauses[paths[side]] += mass * live
        value, best = maximize(clauses, self.sizes[side])
        realized = sum(p * (self.mass - self.payoff(other, best) if side else
                            self.payoff(best, other)) for other, p in against.items())
        if Fraction(value, scale) != realized:
            raise ArithmeticError("best response failed to reproduce value")
        return realized, best

    def bounds(self, landlord, farmers):
        """Any evaluated pair brackets the optimal landlord value, tight iff equilibrium."""
        lower = self.mass - self.response(1, landlord)[0]
        upper = self.response(0, farmers)[0]
        return Fraction(lower, self.mass), Fraction(upper, self.mass)

    def solve(self, rounds=128):
        """Double oracle, stopping only when both unrestricted deviations have zero gain."""
        plans = [[(0,) * len(d)] for d in self.decisions]
        for iteration in range(1, rounds + 1):
            values = [[self.payoff(a, b) for b in plans[1]] for a in plans[0]]
            value, x, y = matrix_game(values)
            mixed = tuple({plan: p for plan, p in zip(pool, dist) if p}
                          for pool, dist in zip(plans, (x, y)))
            high, a = self.response(0, mixed[1])
            farmer, b = self.response(1, mixed[0])
            low = self.mass - farmer
            if low == value == high:
                return value / self.mass, mixed, iteration
            if not low <= value <= high:
                raise ArithmeticError("best responses contradict matrix game")
            if high > value:
                plans[0].append(a)
            if low < value:
                plans[1].append(b)
        raise OverflowError("iteration limit reached, no equilibrium certificate")
