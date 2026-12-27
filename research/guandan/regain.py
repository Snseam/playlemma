"""One binary filter on the frozen Lead proposal. Public observation only."""
from collections import Counter

from engines.guandan import tempo
from projects.guandan.game import Observation
from . import lead

PARAMS = dict(min_power=14, min_gap=2)


def reply(obs, start, free):
    """An actual unreserved legal group, with duplicate faces accounted for."""
    m = obs.moves[start]
    required = max(PARAMS['min_power'], m.strength(obs.level)[1]+PARAMS['min_gap'])
    remaining = Counter(free)
    remaining.subtract(m.cards)
    if min(remaining.values(), default=0) < 0:
        raise ValueError('lead touches a reserved card')
    for i, move in enumerate(obs.moves):
        if (move.kind == m.kind and move.strength(obs.level)[1] >= required
                and Counter(move.cards) <= remaining):
            return i
    return None


def choose(obs: Observation, base: int):
    proposed, proof = lead.choose(obs, base)
    if proof is None:
        return base, None
    event = dict(proof, proposal=proposed, choice=base)
    if proposed == base:
        return base, dict(event, reason='unchanged')
    if proof['base_after'] is None:
        return base, dict(event, reason='unmatched')
    if proof['after'] != proof['base_after']:
        return base, dict(event, reason='unequal')
    _, free = tempo._reserve(obs.hand, obs.moves, obs.level)
    before, after = reply(obs, base, free), reply(obs, proposed, free)
    improves = before is None and after is not None
    event.update(before=before, reply=after, reason='improved' if improves else 'no_gain')
    if improves:
        event['choice'] = proposed
    return event['choice'], event
