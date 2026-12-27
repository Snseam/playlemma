"""Exact landlord points in public re-deals. The farmers share a plan, never private hands."""
from collections import Counter
from fractions import Fraction
from itertools import product

from projects.doudizhu.rules import settle
from research.doudizhu.coalition import Game


class NetGame(Game):
    """Retain every legal continuation, even when an immediate win is possible."""

    def __init__(self, public):
        self.decisions = ({}, {})
        self.paths = (Counter(), Counter())
        self.worlds = self.physical = 0
        self.outcomes = Counter()
        terminals = Counter()

        def walk(state, conditions, weight):
            if state.turn is None:
                score = settle(state)["scores"][state.landlord]
                terminals[conditions, score] += weight
                self.outcomes[score] += 1
                return
            v = state.actor()
            if len(v.actions) == 1:
                walk(state.step(0), conditions, weight)
                return
            side = int(v.seat != v.landlord)
            index = self.decisions[side]
            event = index.setdefault(v, len(index))
            for action in range(len(v.actions)):
                updated = list(conditions)
                updated[side] += ((event, action),)
                walk(state.step(action), tuple(updated), weight)

        for state, weight in public.deals():
            self.physical += weight
            self.worlds += 1
            walk(state, ((), ()), weight)
        self.sizes = tuple(tuple(len(v.actions) for v in team) for team in self.decisions)
        # One common shift preserves incentives across all hands and paths. With
        # exactly one terminal per joint plan and world the two payoffs sum to mass.
        self.bound = max(map(abs, self.outcomes))
        self.mass = 2 * self.bound * self.physical
        for (conditions, score), weight in terminals.items():
            for side, reward in enumerate((self.bound + score, self.bound - score)):
                if reward:
                    self.paths[side][conditions] += weight * reward

    def points(self, fraction):
        return self.bound * (2 * fraction - 1)

    def solve(self, rounds=128):
        normalized, mix, n = super().solve(rounds)
        return self.points(normalized), mix, n

    def bounds(self, landlord, farmers):
        return tuple(self.points(q) for q in super().bounds(landlord, farmers))

    def replay(self, public, mixture):
        """Plain referee evaluation of all support pairs, independent of the clause sums."""
        result = Fraction()
        for plans in product(*mixture):
            p = mixture[0][plans[0]] * mixture[1][plans[1]]
            points = 0
            for state, weight in public.deals():
                while state.turn is not None:
                    v = state.actor()
                    side = int(v.seat != v.landlord)
                    j = self.decisions[side].get(v)
                    if j is None and len(v.actions) != 1:
                        raise ValueError("missing continuation at a nontrivial view")
                    state = state.step(0 if j is None else plans[side][j])
                points += weight * settle(state)["scores"][state.landlord]
            if self.payoff(*plans) != points + self.bound * self.physical:
                raise ArithmeticError("inconsistent terminal reward")
            result += p * points
        return result / self.physical
