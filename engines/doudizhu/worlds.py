"""Independent explicit-world checker for short DDZ54 public positions.

Enumerate all compatible hidden rank allocations. Restrict our own decisions to a
single action for every indistinguishable world. Other seats may condition on the
actual deal, with no cooperation required. Bit sets describe simultaneous wins.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from projects.doudizhu.rules import DECK, State, cards, remove
def worlds(v):
    """An explicit illustrative prior: reserve known cards, then split physical copies uniformly."""
    pool = DECK
    ll_plays = []
    for seat, move in v.history:
        pool = remove(pool, move.cards)
        if seat == v.landlord:
            ll_plays.extend(move.cards)
    pool = remove(pool, v.hand)
    # For a farmer, the other farmer is chosen from nonreserved cards first.
    allowed = list(pool)
    if v.seat != v.landlord:
        for r in v.bottom:
            if r in ll_plays:
                ll_plays.remove(r)
            else:
                allowed.remove(r)
    a = next(i for i in range(3) if i not in (v.landlord, v.seat))
    b = 3 - a - v.seat
    splits = Counter(combinations(allowed, v.counts[a]))
    states = {}
    for j, subset in enumerate(splits):
        hands = [(), (), ()]
        hands[a], hands[b], hands[v.seat] = subset, remove(pool, subset), v.hand
        states[1 << j] = State(tuple(hands), v.bottom, v.seat, v.history, v.bid, v.landlord,
                               v.landlord, v.target, v.leader)
    return states, tuple(splits.values())


def maximal(masks):
    """A simultaneous win on a superset dominates a win on a subset."""
    frontier = []
    for mask in sorted(set(masks), key=int.bit_count, reverse=True):
        if not any(mask | m == m for m in frontier):
            frontier.append(mask)
    return frontier


def branch_results(states, focus):
    # Group by what the decision-maker will see, never by a hidden deal ID.
    groups = defaultdict(dict)
    for bit, state in states.items():
        for index, move in enumerate(state.actions()):
            groups[move][bit] = state.step(index)
    return {m: (sum(group), *solve_table(group, focus)) for m, group in groups.items()}


def solve_table(states, focus):
    """Return Pareto frontier of pure policies, and a separate clairvoyant upper mask."""
    state = next(iter(states.values()))
    all_worlds = sum(states)
    if state.turn is None:
        won = (focus == state.landlord) == (state.winner == state.landlord)
        mask = all_worlds if won else 0
        return [mask], mask
    branches = branch_results(states, focus)
    if state.turn == focus:
        possible = []
        oracle = 0
        for feasible, masks, perfect in branches.values():
            if feasible != all_worlds:
                raise ValueError("own hand differs inside an information set")
            possible.extend(masks)
            oracle |= perfect
        return maximal(possible), oracle
    possible = [all_worlds]
    oracle = all_worlds
    for feasible, masks, perfect in branches.values():
        excluded = all_worlds ^ feasible
        possible = maximal(a & (b | excluded) for a in possible for b in masks)
        oracle &= perfect | excluded
    return possible, oracle


def prove(v):
    if v.landlord is None or sum(v.counts) > 8:
        raise ValueError("requires a contracted position with at most eight cards")
    states, weights = worlds(v)
    full = sum(states)
    branches = branch_results(states, v.seat)
    actions = []
    for i, move in enumerate(v.actions):
        _, frontier, perfect = branches[move]
        if any(mask & ~perfect for mask in frontier):
            raise ValueError("witness exceeds a clairvoyant upper bound")

        def mass(mask):
            return sum(w for n, w in enumerate(weights) if mask & (1 << n))

        # Both values constrain the game AFTER committing to this public action.
        lower = max(map(mass, frontier))
        upper = mass(perfect)
        actions.append(dict(label=move.label, cards=cards(move.cards), lower=lower, upper=upper,
                            guarantee=full in frontier))
    total = sum(weights)
    lo = max(a["lower"] for a in actions)
    hi = max(a["upper"] for a in actions)
    return dict(role="landlord" if v.seat == v.landlord else "farmer",
                hand=cards(v.hand), counts=v.counts, worlds=len(weights), mass=total,
                lower=str(Fraction(lo, total)), upper=str(Fraction(hi, total)), actions=actions,
                guaranteed=lo == total, closed=lo == hi,
                optimal_indices=[i for i, a in enumerate(actions) if a["lower"] == hi])
