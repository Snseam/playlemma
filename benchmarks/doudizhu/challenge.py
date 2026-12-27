"""Duplicate fixed-contract matches. Runtime policies never receive a deal seed."""
from time import perf_counter_ns

import numpy as np

from benchmarks.doudizhu import douzero, rlcard_v1
from engines.doudizhu import compact, ensemble, player
from projects.doudizhu.rules import TRUMPS, deal, settle


def select(v, name, rng):
    if name in ("WP", "ADP"):
        return douzero.choose(v, name)
    if name == "RLCard":
        return rlcard_v1.choose(v, rng)
    if name == "v4":
        return compact.choose(v)
    if name == "v5":
        return ensemble.choose(v, douzero)
    return player.choose(v, name)


def match(seed, landlord, farmer, previous=None, rerun=False, auction=False):
    state = deal(seed)
    while state.landlord is None and state.turn is not None:
        action = player.choose(state.actor(), "v2") if auction else int(state.turn == seed % 3)
        state = state.step(action)
    random = np.random.RandomState(610041) if "RLCard" in (landlord, farmer) else None
    times = [0, 0]
    steps = [0, 0]
    trace = []
    while state.turn is not None:
        side = int(state.turn != state.landlord)
        v = state.actor()
        if previous is not None and not rerun:
            i = previous["actions"][len(trace)]
        else:
            policy = farmer if side else landlord
            start = perf_counter_ns()
            i = select(v, policy, random)
            times[side] += perf_counter_ns() - start
        trace.append(i)
        steps[side] += 1
        state = state.step(i)
    scores = settle(state)["scores"]
    bombs = sum(m.kind in TRUMPS for _, m in state.history)
    result = {"landlord": state.landlord, "actions": trace, "scores": scores, "bombs": bombs, "turns": steps,
              "time_ns": previous["time_ns"] if previous else times}
    if previous is not None and result != previous:
        raise ValueError(f"different match {(seed, landlord, farmer)}")
    return result


def duplicate(seed, player_a, player_b, old=None, rerun=False, auction=False):
    return [match(seed, a, b, old[i] if old else None, rerun, auction)
            for i, (a, b) in enumerate(((player_a, player_b), (player_b, player_a)))]
