"""Small exact sequence-form LPs after partner wins first in GD108.

Opponents are one informed adversary. It fixes the hidden deal before our
private coin flips, then sees our actual plays. We retain perfect recall.
All payoffs on these branches are positive (+1, +2, +3).
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from itertools import combinations, takewhile

from engines.guandan.endgame import unseen
from projects.guandan.cards import PASS
from projects.guandan.game import Observation, State


class _Limit(Exception):
    pass


def _add(row, other, factor):
    for i, v in other.items():
        new = row.get(i, 0) + v * factor
        if new:
            row[i] = new
        else:
            row.pop(i, None)


def _dot(row, x):
    return sum(v * x[j] for j, v in row.items())


@dataclass(frozen=True)
class Witness:
    value: Fraction
    primal: tuple[Fraction, ...]
    dual: tuple[Fraction, ...]
    pivots: int


class Program:
    """max c x with A x <= b, x >= 0, b >= 0. The all-zero start is feasible."""
    def __init__(self, max_rows):
        self.max_rows = max_rows
        self.rows = []
        self.rhs = []
        self.n = 0

    def var(self):
        self.n += 1
        return self.n - 1

    def bound(self, terms, b=0):
        if len(self.rows) >= self.max_rows:
            raise _Limit
        if b < 0:
            raise ValueError("initial slack must be feasible")
        self.rows.append(terms)
        self.rhs.append(b)

    def verify(self, objective, witness):
        x, y = witness.primal, witness.dual
        if (len(x) != self.n or len(y) != len(self.rows) or min(*x, *y) < 0
                or any(_dot(a, x) > b for a, b in zip(self.rows, self.rhs, strict=True))):
            raise ValueError("infeasible primal or negative multipliers")
        dual = {}
        for a, multiplier in zip(self.rows, y, strict=True):
            _add(dual, a, multiplier)
        if any(dual.get(i, 0) < objective.get(i, 0) for i in range(self.n)):
            raise ValueError("infeasible dual multipliers")
        upper = sum(a * b for a, b in zip(self.rhs, y, strict=True))
        if upper != witness.value or witness.value != _dot(objective, x):
            raise ValueError("nonzero duality gap")

    def solve(self, objective, max_pivots=1800):
        # Sparse exact simplex. Bland's rule resolves degeneracy without rounding.
        basis = list(range(self.n, self.n + len(self.rows)))
        rows = [a.copy() for a in self.rows]
        rhs = list(map(Fraction, self.rhs))
        for a, slack in zip(rows, basis, strict=True):
            a[slack] = 1
        costs = objective.copy()
        for pivots in range(max_pivots + 1):
            col = min((j for j, v in costs.items() if v > 0), default=None)
            if col is None:
                values = dict(zip(basis, rhs, strict=True))
                x = tuple(values.get(i, Fraction()) for i in range(self.n))
                y = tuple(-Fraction(costs.get(i + self.n, 0)) for i in range(len(self.rows)))
                result = Witness(_dot(objective, x), x, y, pivots)
                self.verify(objective, result)
                return result
            _, _, r = min((rhs[i] / a[col], basis[i], i)
                          for i, a in enumerate(rows) if a.get(col, 0) > 0)
            basis[r] = col
            divisor = Fraction(rows[r][col])
            rows[r] = {j: v / divisor for j, v in rows[r].items()}
            rhs[r] /= divisor
            for i, row in enumerate(rows):
                if i != r and col in row:
                    scale = row[col]
                    rhs[i] -= scale * rhs[r]
                    _add(row, rows[r], -scale)
            _add(costs, rows[r], -costs[col])
        raise _Limit


def _deals(obs):
    pool = unseen(obs)
    a, b = obs.seat ^ 1, obs.seat ^ 3
    passed = 0
    if obs.target:
        passed = sum(1 for _ in takewhile(lambda t: t[1] == PASS, reversed(obs.history)))
    multiplicities = Counter(combinations(pool, obs.counts[a]))
    for cards, weight in multiplicities.items():
        rest = list(pool)
        for c in cards:
            rest.remove(c)
        hands = [()] * 4
        hands[obs.seat], hands[a], hands[b] = obs.hand, cards, tuple(rest)
        yield State(tuple(hands), obs.seat, obs.level, target=obs.target, leader=obs.leader,
                    passes=passed, order=obs.order), weight


def _next(state, i):
    return replace(state.play(i), history=())


@dataclass(frozen=True)
class Solution:
    value: Fraction
    probabilities: tuple[Fraction, ...]
    payoffs: tuple[Fraction, ...]
    multiplicities: tuple[int, ...]
    proof: Witness
    nodes: int


def solve(obs: Observation, *, average=False, max_cards=7, max_nodes=5000,
          max_rows=1000) -> Solution | None:
    """Certify maximin or a stipulated finite prior; refuse over-budget cases."""
    if (obs.order != (obs.seat ^ 2,) or obs.tribute or obs.resisted
            or sum(obs.counts) > max_cards):
        return None
    seat = obs.seat
    lp = Program(max_rows)
    roots, weights = zip(*_deals(obs), strict=True)
    choices = {}
    revealed = set()
    nodes = 0

    def visit():
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise _Limit

    @cache
    def perfect(state):
        visit()
        if seat in state.order:
            return 4 - state.order.index(seat)
        select = max if state.turn == seat else min
        return select(perfect(_next(state, i)) for i in range(len(state.actions())))

    def tree(group, history, reach):
        """One public history, mapping possible initial deals to residual states."""
        visit()
        first = next(iter(group.values()))
        if seat in first.order:
            reward = 4 - first.order.index(seat)
            return {w: {reach: reward} for w in group}
        if history and len(group) == 1:
            # This public history suffices to reconstruct the allocation.
            revealed.add(history)
            return {w: {reach: perfect(state)} for w, state in group.items()}

        if first.turn == seat:
            moves = first.actions()
            if any(s.actions() != moves for s in group.values()):
                raise ValueError("private information reached the action set")
            final = next((i for i, m in enumerate(moves) if len(m.cards) == len(first.hands[seat])), None)
            if final is not None:
                choices[history] = {final: reach}
                return {w: {reach: 3} for w in group}
            # The same realization weights apply to every private deal.
            actions = {i: lp.var() for i in range(len(moves))} if len(moves) > 1 else {0: reach}
            choices[history] = actions
            if len(actions) > 1:
                # Slack is safe since every continuation pays at least one.
                lp.bound({reach: -1, **dict.fromkeys(actions.values(), 1)})
            results = {w: {} for w in group}
            for i, child in actions.items():
                future = {w: _next(s, i) for w, s in group.items()}
                for w, terms in tree(future, history + (moves[i],), child).items():
                    _add(results[w], terms, 1)
            return results

        # Opponents choose in knowledge of the allocation. Our subsequent
        # strategy can condition on the public move, never the hidden split.
        children = defaultdict(dict)
        for w, state in group.items():
            for i, action in enumerate(state.actions()):
                children[action][w] = _next(state, i)
        replies = defaultdict(list)
        for m, states in children.items():
            for w, terms in tree(states, history + (m,), reach).items():
                if terms not in replies[w]:
                    replies[w].append(terms)
        result = {}
        for w, terms in replies.items():
            if len(terms) == 1:
                result[w] = terms[0]
            else:
                t = lp.var()
                for term in terms:
                    row = {t: 1}
                    _add(row, term, -1)
                    lp.bound(row)
                result[w] = {t: 1}
        return result

    def respond(state, history):
        # Separate best-response calculation against the recovered behavioral
        # strategy for each FIXED allocation. Max only once public facts
        # determine the remaining hands uniquely.
        if seat in state.order:
            return Fraction(4 - state.order.index(seat))
        if history in revealed:
            return Fraction(perfect(state))
        moves = state.actions()
        if state.turn != seat:
            return min(respond(_next(state, i), history + (m,)) for i, m in enumerate(moves))
        return sum(p * respond(_next(state, i), history + (moves[i],))
                   for i, p in distribution(history).items() if p)

    def distribution(history):
        masses = {i: witness.primal[j] for i, j in choices[history].items()}
        total = sum(masses.values())
        if not total:
            return {min(masses): Fraction(1)}
        return {i: mass / total for i, mass in masses.items()}

    try:
        unit = lp.var()
        lp.bound({unit: 1}, 1)
        values = tree(dict(enumerate(roots)), (), unit)
        objective = {}
        if average:
            for w, term in values.items():
                _add(objective, term, Fraction(weights[w], sum(weights)))
        else:
            lower = lp.var()
            objective[lower] = 1
            for term in values.values():
                row = {lower: 1}
                _add(row, term, -1)
                lp.bound(row)
        witness = lp.solve(objective)
        outcomes = tuple(respond(s, ()) for s in roots)
        actual = (sum(p * w for p, w in zip(outcomes, weights, strict=True)) / sum(weights)
                  if average else min(outcomes))
        if actual != witness.value:
            raise ValueError("behavioral strategy failed the best-response test")
        mix = distribution(())
        return Solution(actual, tuple(mix.get(i, Fraction()) for i in range(len(obs.moves))),
                        outcomes, weights, witness, nodes)
    except _Limit:
        return None
    finally:
        perfect.cache_clear()
