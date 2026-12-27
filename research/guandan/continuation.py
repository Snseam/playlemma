"""Permit a Regain lead only if a high reply consumes one full free group."""
from dataclasses import replace

from engines.guandan import tempo
from projects.guandan.cards import legal, wild
from projects.guandan.game import Observation
from . import lead, regain


def candidates(obs, event):
    """Return (action id, leads left after reply), or None on budget failure."""
    start = obs.moves[event['proposal']]
    _, free = tempo._reserve(obs.hand, obs.moves, obs.level)
    for face in start.cards:
        free.remove(face)
    cards = tuple(free)
    moves = legal(cards, obs.level)
    heart = wild(obs.level)

    def pattern(m):
        return tuple(sorted(17 if c == heart else c//4 for c in m.cards))

    if len(cards) == 1:
        costs = {pattern(moves[0]): 0}
    else:
        # Remaining free cards cannot contain a bomb. No new declaration
        # is created by removing cards. Keep every physical reply below.
        sub = lead.partition(replace(obs, hand=cards, moves=moves))
        if sub is None or sub[0]:
            return None
        costs = {pattern(moves[i]): n for i, n in sub[2].items()}
    if min(costs.values()) + 1 != event['after']:
        raise ValueError('inconsistent free-hand decomposition')
    floor = max(regain.PARAMS['min_power'], start.strength(obs.level)[1]+regain.PARAMS['min_gap'])
    index = {m: i for i, m in enumerate(obs.moves)}
    return [[index[m], costs[pattern(m)]] for m in moves
            if m.kind == start.kind and m.strength(obs.level)[1] >= floor]


def restrict(obs: Observation, base, original, event):
    if original == base:
        return base, event
    replies = candidates(obs, event)
    if replies is None:
        return base, dict(event, choice=base, reason='budget')
    valid = [i for i, n in replies if n == event['after'] - 1]
    action = original if valid else base
    return action, dict(event, choice=action, reason='keep' if valid else 'split',
                        replies=replies, valid=valid)


def choose(obs: Observation, base):
    return restrict(obs, base, *regain.choose(obs, base))
