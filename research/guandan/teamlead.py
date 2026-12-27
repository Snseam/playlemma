"""One-shot lead selection using paired public-information V7 continuations."""
from hashlib import sha256
import json
from random import Random

from engines.guandan.endgame import unseen
from projects.guandan.game import Observation, State
from research.guandan import continuation

WORLDS = 6


def key(obs: Observation):
    """No deal ID, seat-assignment flag, future action or actual allocation."""
    if (type(obs) is not Observation or obs.target is not None or obs.leader is not None
            or obs.order or obs.tribute or obs.resisted):
        raise ValueError('only single-deal leads before first place')
    history = [(s, m.kind, m.cards, m.rank, m.pair) for s, m in obs.history]
    fields = ['teamlead-1', obs.seat, obs.hand, obs.counts, obs.level, history]
    return sha256(json.dumps(fields, separators=(',', ':')).encode()).hexdigest()


def worlds(obs: Observation):
    rng = Random(key(obs))
    pool = sorted(unseen(obs))
    for _ in range(WORLDS):
        rng.shuffle(pool)
        hands = []
        offset = 0
        for seat, n in enumerate(obs.counts):
            if seat == obs.seat:
                hands.append(obs.hand)
            else:
                hands.append(tuple(sorted(pool[offset:offset+n])))
                offset += n
        root = State(tuple(hands), obs.seat, obs.level, (obs.level, obs.level), history=obs.history)
        if offset != len(pool) or root.observe() != obs:
            raise ValueError('allocation violates public information')
        yield root


def finish(root, action, v7):
    """Play all seats with V7, each from its own observation."""
    state = root.play(action)
    leader = None
    while state.turn is not None:
        if state.target is None and leader is None:
            leader = state.turn
        state = state.play(v7(state.observe()))
    return [state.scores[root.turn], leader, len(state.history)-len(root.history)]


def compare(obs: Observation, v7):
    """Called only until the first disagreement. Both branches share each deal."""
    base = v7(obs)
    alternative, _ = continuation.choose(obs, base)
    if alternative == base:
        return None
    trials = [[finish(root, action, v7) for action in (base, alternative)]
              for root in worlds(obs)]
    margin = sum(right[0]-left[0] for left, right in trials)
    return dict(step=len(obs.history), seat=obs.seat, public=key(obs), base=base,
                alternative=alternative, trials=trials, margin=margin,
                choice=alternative if margin > 0 else base)
