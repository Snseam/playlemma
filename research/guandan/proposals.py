"""Standard-library residual-hand proposals. No external model or live deal."""
from functools import lru_cache
import json
import math
from pathlib import Path
from random import Random

from engines.guandan.endgame import unseen
from .allocation import Context


@lru_cache(maxsize=1)
def parameters():
    path = Path(__file__).resolve().parents[2]/"benchmarks/guandan/belief/ranker.json"
    p = json.loads(path.read_text())
    p['hidden'] = list(zip(*p['w1']))
    return p


def rank(x):
    p = parameters()
    z = [(v-m)/s for v, m, s in zip(x, p['mean'], p['scale'], strict=True)]
    hidden = [math.tanh(math.sumprod(z, w) + b) for w,b in zip(p['hidden'], p['bias'], strict=True)]
    return math.sumprod(hidden, p['w2'])


def propose(obs, draws=64, swaps=80, chains=8):
    """Random restarts, followed by targeted exploration via one-card exchanges.

    A high-score ensemble for search, not an unbiased sample of the posterior.
    A proposal is a complete legal split of the unseen multiset. The true split
    and the deal's random seed are never arguments. No order/tribute allowed.
    """
    if draws < chains or chains < 1 or swaps < 0:
        raise ValueError('bad sample budget')
    others = [p for p in range(4) if p != obs.seat]
    contexts = {p: Context.from_view(obs, p) for p in others}
    cache = {}

    def value(seat, hand):
        if len(hand) > 12:
            return 0.
        key = seat, hand
        if key not in cache:
            cache[key] = rank(contexts[seat].features(hand))
        return cache[key]

    scores = {}

    def score(hands):
        if hands not in scores:
            scores[hands] = sum(value(p, hands[p]) for p in others)
        return scores[hands]

    pool = list(unseen(obs))
    rng = Random(627781 + sum((i+1)*c for i, c in enumerate(obs.hand)))
    for _ in range(draws):
        rng.shuffle(pool)
        offset = 0
        hands = [obs.hand] * 4
        for p in others:
            hands[p] = tuple(sorted(pool[offset:offset+obs.counts[p]]))
            offset += obs.counts[p]
        score(tuple(hands))

    population = sorted(scores, key=scores.get, reverse=True)[:chains]
    for i in range(swaps):
        k = i % len(population)
        old = population[k]
        a,b = rng.sample(others, 2)
        x,y = list(old[a]), list(old[b])
        left, right = rng.randrange(len(x)), rng.randrange(len(y))
        x[left], y[right] = y[right], x[left]
        trial = list(old)
        trial[a], trial[b] = tuple(sorted(x)), tuple(sorted(y))
        trial = tuple(trial)
        delta = score(trial) - score(old)
        if delta >= 0 or rng.random() < math.exp(.85*delta):
            population[k] = trial
    return scores
