"""Exact, small zero-sum games and pure best responses. Only integer/rational arithmetic."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import prod


def matrix_game(payoff):
    """Solve a nonnegative game for the maximizing rows and minimizing columns.

    Add one so A is strictly positive. The packing LP max sum(y), A y <= 1
    has a slack basis. Its primal and dual give both mixed strategies after
    normalization. Use Bland's rule and verify all best-response inequalities.
    """
    rows, cols = len(payoff), len(payoff[0])
    if any(len(r) != cols or min(r) < 0 for r in payoff):
        raise ValueError("expected a rectangular nonnegative game")
    tableau = []
    for i, row in enumerate(payoff):
        tableau.append([Fraction(x + 1) for x in row] +
                       [Fraction(i == j) for j in range(rows)] + [Fraction(1)])
    tableau.append([Fraction(-1)] * cols + [Fraction(0)] * (rows + 1))
    basis = list(range(cols, cols + rows))
    while True:
        entering = next((j for j, c in enumerate(tableau[-1][:-1]) if c < 0), None)
        if entering is None:
            break
        _, _, i = min((r[-1] / r[entering], basis[i], i)
                      for i, r in enumerate(tableau[:-1]) if r[entering] > 0)
        basis[i] = entering
        pivot = tableau[i][entering]
        tableau[i] = [x / pivot for x in tableau[i]]
        for k, row in enumerate(tableau):
            if i != k and (c := row[entering]):
                tableau[k] = [x - c * y for x, y in zip(row, tableau[i])]
    total = tableau[-1][-1]
    x = tuple(a / total for a in tableau[-1][cols:-1])
    primal = {j: row[-1] for j, row in zip(basis, tableau)}
    y = tuple(primal.get(j, Fraction(0)) / total for j in range(cols))
    value = 1 / total - 1
    if (sum(x) != 1 or sum(y) != 1 or min(*x, *y) < 0 or
            max(sum(a * p for a, p in zip(row, y)) for row in payoff) != value or
            min(sum(a * p for a, p in zip(col, x)) for col in zip(*payoff)) != value):
        raise ArithmeticError("matrix equilibrium did not verify")
    return value, x, y


def maximize(clauses, sizes, limit=250_000):
    """Maximize a sum of weighted conjunctions of (information set, action).

    A variable is shared wherever the *same player* cannot distinguish two
    histories. Eliminate it by maximizing the sum of all factors touching it,
    keeping the maximizing action for every assignment of the neighbors.
    """
    tables = defaultdict(lambda: defaultdict(int))
    # An action that occurs in every positive term involving its variable
    # weakly dominates each alternative, independent of the remaining choices.
    possible = defaultdict(set)
    for terms, weight in clauses.items():
        if weight < 0:
            raise ValueError("expected nonnegative payoffs")
        for j, a in terms:
            possible[j].add(a)
    policy = [0] * len(sizes)
    for j, values in possible.items():
        if len(values) == 1:
            policy[j] = next(iter(values))
    for terms, weight in clauses.items():
        active = sorted((j, a) for j, a in terms if len(possible[j]) > 1)
        key = tuple(j for j, _ in active)
        tables[key][tuple(a for _, a in active)] += weight
    trace = []
    while True:
        neighbors = defaultdict(set)
        for scope in tables:
            for j in scope:
                neighbors[j].update(scope)
        if not neighbors:
            break
        cost, var = min((prod(sizes[v] for v in scope), j) for j, scope in neighbors.items())
        if cost > limit:
            raise OverflowError("best-response table exceeds budget, no certificate")
        scope = tuple(sorted(neighbors[var] - {var}))
        positions = {v: k for k, v in enumerate((*scope, var))}
        group = [(tuple(positions[v] for v in key), tables.pop(key))
                 for key in list(tables) if var in key]
        choices, result = {}, {}
        for rest in product(*(range(sizes[j]) for j in scope)):
            best, choice = -1, None
            for a in range(sizes[var]):
                values = rest + (a,)
                score = sum(table.get(tuple(values[k] for k in indices), 0)
                            for indices, table in group)
                if score > best:
                    best, choice = score, a
            result[rest] = best
            choices[rest] = choice
        trace.append((var, scope, choices))
        # Marginalization often leaves a constant along one or more axes. Keep
        # the complete decision witness while dropping irrelevant dimensions
        # for later maximizations.
        for k in reversed(range(len(scope))):
            reduced = {key[:k] + key[k + 1:]: val for key, val in result.items() if not key[k]}
            if all(reduced[key[:k] + key[k + 1:]] == val for key, val in result.items()):
                scope = scope[:k] + scope[k + 1:]
                result = reduced
        for rest, score in result.items():
            tables[scope][rest] += score
    for var, scope, choices in reversed(trace):
        policy[var] = choices[tuple(policy[j] for j in scope)]
    return tables[()][()], tuple(policy)
