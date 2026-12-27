"""A lead-only ablation of frozen V7, using the active seat's observation."""
from collections import Counter, defaultdict
from functools import lru_cache

from engines.guandan import tempo
from projects.guandan.cards import BOMBS, power, wild
from projects.guandan.game import Observation

PARAMS = dict(max_states=6000, min_hand=7, turn_cost=32, high_cost=5,
              regain=10, length=2, quiet_single=7, joker_cost=10)


def partition(obs, preferred=None):
    """Return each legal free lead and the exact minimum free leads after it.

    Reserve a disjoint set of bombs first. There is no straight flush left
    in the free cards, so suits can no longer affect an ordinary partition.
    Wild hearts have their own bucket, separate from natural level cards.
    """
    stock, free = tempo._reserve(obs.hand, obs.moves, obs.level)
    if not free:
        return None
    heart = wild(obs.level)
    available = Counter(free)
    # One nibble per rank, highest bit reserved to detect underflow.
    unit = {c: 1 << (4 * (17 if c == heart else c//4)) for c in available}
    top = sum(8*u for u in set(unit.values()))
    hand = sum(unit[c] for c in free)
    if hand & top:
        return None
    choices = {}
    by_rank = defaultdict(list)
    for idx, move in enumerate(obs.moves):
        if any(n > available[c] for c, n in Counter(move.cards).items()):
            continue
        if move.kind in BOMBS:
            return None
        pattern = sum(unit[c] for c in move.cards)
        if pattern not in choices:
            for u in {unit[c] for c in move.cards}:
                by_rank[u].append((pattern, len(move.cards)))
        key = (move.strength(obs.level)[1], idx == preferred, -idx)
        if pattern not in choices or key > choices[pattern][0]:
            choices[pattern] = key, idx
    if len(choices) < 2:
        return None
    pivots = sorted(by_rank, key=lambda u: (len(by_rank[u]), u))
    for group in by_rank.values():
        group.sort(key=lambda pair: -pair[1])
    states = 0

    @lru_cache(None)
    def minimum(left, size):
        nonlocal states
        if not left:
            return 0
        if left in choices:
            return 1
        states += 1
        if states > PARAMS['max_states']:
            raise OverflowError
        # Every partition covers the chosen rank at least once. All groups
        # commute in this uninterrupted-lead calculation.
        u = next(u for u in pivots if left & (7*u))
        best = size
        for pattern, n in by_rank[u]:
            rest = left - pattern
            if rest & top:
                continue
            best = min(best, 1 + minimum(rest, size-n))
            if best == max(2, (size+5)//6):
                break
        return best

    try:
        costs = {idx: minimum(hand-p, len(free)-len(obs.moves[idx].cards))
                 for p, (_, idx) in choices.items()}
    except OverflowError:
        return None
    finally:
        minimum.cache_clear()
    return stock, free, costs


def choose(obs: Observation, base: int):
    """Return a legal lead and its public explanation, or leave V7 unchanged."""
    if (obs.order or obs.target is not None or len(obs.hand) < PARAMS['min_hand']
            or obs.moves[base].kind in BOMBS or obs.counts[obs.seat ^ 2] <= 3):
        return base, None
    plan = partition(obs, base)
    if plan is None:
        return base, None
    stock, free, costs = plan
    if min(costs.values()) + len(stock) <= 1:
        return base, None
    level = obs.level
    ranks = Counter(c//4 for c in free)
    enemies = [obs.counts[obs.seat ^ d] for d in (1, 3)]
    p = PARAMS

    def score(i):
        m = obs.moves[i]
        size = len(m.cards)
        rank = m.strength(level)[1]
        expense = sum(max(0, power(c//4, level)-13) for c in m.cards)
        # A low lead with a matching high answer is easier to recapture.
        can_take = m.kind in ('single', 'pair', 'triple') and any(
            n - sum(c//4 == r for c in m.cards) >= size and power(r, level) >= max(14, rank+2)
            for r,n in ranks.items())
        value = (-p['turn_cost'] * costs[i] - p['high_cost'] * expense
                 - p['joker_cost'] * sum(c >= 60 for c in m.cards)
                 - 2*rank + p['length'] * size + p['regain'] * can_take
                 + p['quiet_single'] * (size == 1 and rank <= 10)
                 - 70 * (size in enemies and size <= 3))
        return value, i == base, -i

    choice = max(costs, key=score)
    return choice, dict(base=base, choice=choice, bombs=len(stock), free=len(free),
                        after=costs[choice], base_after=costs.get(base), candidates=len(costs))
