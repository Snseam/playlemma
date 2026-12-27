"""Isolate final comparisons in seven rule policies without changing the rules."""

import argparse
import json
import math
import platform
import struct
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.ranking import select
from benchmarks.backend.uniform import Uniform

CASES = (
    "pp45/phase2/style0",
    "pp45/phase2/style1",
    "pp45/phase2/v2max",
    "guandan/v0/greedy",
    "guandan/reserve/default",
    "guandan/v5/tempo",
    "doudizhu/RLCard/rule-v1",
)
FIRST, COUNT = 92018001, 4


def order_key(value):
    """Exact ordering only. A key is never an additive reward or probability."""
    require(type(value) in (int, float), "expected numeric score")
    number = float(value)
    require(math.isfinite(number) and number == value, "unsafe conversion")
    (magnitude,) = struct.unpack(">q", struct.pack(">d", abs(number)))
    return -magnitude if number < 0 else magnitude


def encode_tuple(key):
    """Fixed arity within each call. One base-32768 digit per small signed integer."""
    require(type(key) is tuple and len(key) in (3, 4), "bad tuple")
    encoded = 0
    for digit in key:
        require(type(digit) is int and -16384 <= digit <= 16383, "bad digit")
        encoded = encoded * 32768 + digit + 16384
    # Narrow signed range so negation for min also fits.
    require(encoded < 2**63, "tuple overflow")
    return encoded


class Chooser:
    def __init__(self, backend):
        self.backend = backend
        self.calls = self.cells = self.ties = 0

    def pick(self, scores, *, low=False):
        require(len(scores) > 0, "no comparisons")
        if len(scores) == 1:
            return 0
        if type(scores[0]) is tuple:
            require(
                all(type(x) is tuple and len(x) == len(scores[0]) for x in scores),
                "mixed tuple widths",
            )
            values = [encode_tuple(x) for x in scores]
        else:
            values = [order_key(x) for x in scores]
        if low:
            values = [-x for x in values]
        index = select(self.backend, values)
        best = (min if low else max)(scores)
        require(index == scores.index(best), "changed original tie order")
        self.calls += 1
        self.cells += len(scores)
        self.ties += scores.count(best) > 1
        return index

    def style(self, moves, *, key):
        return moves[self.pick([key(m) for m in moves])]

    def greedy(self, indices, *, key):
        values = [key(i) for i in indices]
        return indices[self.pick([(n, *strength) for n, strength in values], low=True)]

    def reserve(self, values, *args, **kwargs):
        # Only the final ranking is a materialized list. Preserve the generator
        # of enemy card counts and its default for an empty sequence.
        if type(values) is list and not args and not kwargs:
            return values[self.pick(values, low=True)]
        return min(values, *args, **kwargs)

    def tempo(self, values, *args, **kwargs):
        if type(values) is not type({}.values()) or args or kwargs:
            return max(values, *args, **kwargs)
        entries = tuple(values)
        return entries[self.pick(entries)]

    def follow(self, agent, state, original):
        # Work on the same public, string-encoded action identities as the adapter.
        raw = state["raw_obs"]
        history = raw["trace"]
        if history and not (len(history) >= 3 and history[-1][1] == history[-2][1] == "pass"):
            target = history[-1][1]
            if target == "pass":
                target = history[-2][1]
            kind = raw["types"][target][0][0]
            matching = [
                action
                for action in raw["actions"]
                if action != "pass" and raw["types"][action][0][0] == kind
            ]
            if matching:
                ranks = [int(raw["types"][x][0][1]) for x in matching]
                require(max(ranks) < 1000, "rank outside rule")
                return matching[self.pick(ranks, low=True)]
        return original(agent, state)


def prepare(case, seed, probe):
    game, _, name = case.split("/")
    if game == "pp45":
        from phase2 import strategy
        from pp45 import forecast
        from pp45.engine import deal
        from pp45.player import View

        def choose(state, _):
            view = View.from_state(state)
            index, _mode = strategy.choose(view, name)
            require(type(index) is int and 0 <= index < len(view.actions), "illegal move")
            return index, state.play(view.actions[index])

        def clear():
            forecast._continue.cache_clear()
            forecast._rollout.cache_clear()

        hook = (strategy, "_max", probe.pick) if name == "v2max" else (forecast, "max", probe.style)
        return deal(seed), choose, hook, clear, lambda s: s.winner is None
    if game == "guandan":
        from benchmarks.guandan import opponent
        from engines.guandan import policy, tempo
        from projects.guandan.game import deal

        actor, hook = {
            "greedy": (policy.greedy, (policy, "min", probe.greedy)),
            "default": (opponent.reserve, (opponent, "min", probe.reserve)),
            "tempo": (tempo.choose, (tempo, "max", probe.tempo)),
        }[name]

        def choose(state, _):
            index = actor(state.observe())
            return index, state.play(index)

        return deal(seed, 2 + seed - FIRST), choose, hook, None, lambda s: s.turn is not None
    import numpy as np

    from benchmarks.doudizhu import rlcard_v1
    from projects.doudizhu.rules import deal

    state = deal(seed)
    while state.landlord is None:
        state = state.step(int(state.turn == seed % 3))
    rng = [np.random.RandomState(610041) for _ in range(2)]
    rule = rlcard_v1.DouDizhuRuleAgentV1
    old = rule.step

    def step(agent, record):
        return probe.follow(agent, record, old)

    def choose(state, side):
        index = rlcard_v1.choose(state.actor(), rng[side])
        return index, state.step(index)

    return state, choose, (rule, "step", step), None, lambda s: s.turn is not None


def compare(case, backend, deadline):
    from contextlib import nullcontext

    require(case in CASES, "unregistered case")
    times = [[], []]
    probe = Chooser(backend)
    games = []
    for seed in range(FIRST, FIRST + COUNT):
        state, choose, hook, clear, running = prepare(case, seed, probe)
        trace = sha256()
        before = len(times[0])
        while running(state):
            require(perf_counter_ns() < deadline, "budget exceeded")
            results = []
            for side in (0, 1) if seed % 2 else (1, 0):
                if clear:
                    clear()
                with patch.object(*hook, create=True) if side else nullcontext():
                    start = perf_counter_ns()
                    result = choose(state, side)
                    times[side].append(perf_counter_ns() - start)
                results.append(result)
            require(results[0] == results[1], "action or successor changed")
            index, state = results[0]
            trace.update(repr((index, state)).encode())
        if case.startswith("doudizhu/"):
            from projects.doudizhu.rules import settle

            scores = settle(state)["scores"]
        else:
            scores = state.scores
        require(sum(scores) == 0, "invalid settlement")
        games.append(
            {
                "seed": seed,
                "steps": len(times[0]) - before,
                "scores": scores,
                "trace_sha256": trace.hexdigest(),
            }
        )
    require(probe.calls > 0, "no native comparisons")
    return {
        "id": case,
        "native_calls": probe.calls,
        "keys": probe.cells,
        "ties": probe.ties,
        "original": timing(times[0]),
        "candidate": timing(times[1]),
        "games": games,
    }


def run(library):
    from chalkstub.cpu import NativeCPU

    start = perf_counter_ns()
    pin = sha256(library.read_bytes()).hexdigest()
    cpu = Uniform(NativeCPU(library))
    trials = [compare(case, cpu, start + 180_000_000_000) for case in CASES]
    require(perf_counter_ns() - start <= 180_000_000_000, "budget exceeded")
    require(pin == sha256(library.read_bytes()).hexdigest(), "library drift")
    return {
        "schema": "playlemma.choices/v1",
        "library_sha256": pin,
        "scope": "one-world order comparisons only, shared caches, retain original",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "trials": trials,
        "elapsed_ns": perf_counter_ns() - start,
        "equivalence": "pass",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().library), allow_nan=False, sort_keys=True))
