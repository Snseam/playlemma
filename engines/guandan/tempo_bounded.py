"""V5 variant for a bounded CPU budget. The frozen V5 implementation stays unchanged."""

from dataclasses import replace

from projects.guandan.cards import BOMBS, PASS, wild
from . import policy, tempo


def _representatives(obs):
    """Group suit variants only where the V5 score cannot distinguish them.

    Above twelve cards there is no leftover-group test. For a fixed ordinary
    declaration, counts by rank and number of wilds, the only suit-dependent
    term is the number of distinct reserved faces touched. Preserve every bomb
    (also needed by _reserve) and the first best scoring ordinary representative.
    """
    heart = wild(obs.level)
    stock, free = tempo._reserve(obs.hand, obs.moves, obs.level)
    # Each distinct face contributes at most once even if both copies are used.
    reserved = {c for bomb in stock for c in bomb.cards}
    remaining = {c: free.count(c) for c in reserved}
    reps = {}
    indices = []
    for i, m in enumerate(obs.moves):
        if m == PASS or m.kind in BOMBS:
            indices.append(i)
            continue
        key = (m.kind, m.rank, m.pair, tuple(c // 4 for c in m.cards if c != heart))
        last = reps.get(key)
        if last and not last[0]:
            continue
        count = sum(m.cards.count(c) > remaining[c] for c in reserved if c in m.cards)
        if last is None or count < last[0]:
            reps[key] = count, i
    indices.extend(index for _, index in reps.values())
    return sorted(indices)


def choose(obs):
    if len(obs.moves) == 1:
        return 0
    # Once first place is settled, limit exact game-tree work to small endings.
    # The fallback still optimizes the signed team score from this seat alone.
    if obs.order and 7 < sum(obs.counts) <= 14:
        return policy.choose(obs, "fast")
    if len(obs.hand) <= 12 or len(obs.moves) < 24:
        return tempo.choose(obs)
    indices = _representatives(obs)
    reduced = replace(obs, moves=tuple(obs.moves[i] for i in indices))
    return indices[tempo.choose(reduced)]
