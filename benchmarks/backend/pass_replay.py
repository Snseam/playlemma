"""Observe v4plain at the two weighted returns and at the final decision."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter_ns as clock
from unittest.mock import patch

from phase2 import strategy, stronger
from pp45.engine import deal
from pp45.player import View

from benchmarks.backend.doudizhu import bits, require, timing

STARTS = (92006001, 92039001, 92040001)
DEALS = 2


class Observer:
    def __init__(self, score):
        self.score = score
        self.pick = strategy._max
        self.inner = sha256()
        self.final = sha256()
        self.calls = self.samples = self.passed = self.mixed = 0
        self.decisions = self.scores = self.ties = 0

    def record(self, hand, move, samples):
        result = self.score(hand, move, samples)
        total, chosen, part, passed = result
        require(chosen == move, "move changed")
        self.inner.update(repr((hand, move, samples, passed)).encode())
        self.inner.update(bits((total, part)))
        self.calls += 1
        self.samples += len(samples)
        self.passed += len(passed)
        self.mixed += 0 < len(passed) < len(samples)
        return result

    def choose(self, scores):
        index = self.pick(scores)
        require(index == scores.index(max(scores)), "tie order")
        self.final.update(len(scores).to_bytes(4, "little"))
        self.final.update(bits(scores))
        self.decisions += 1
        self.scores += len(scores)
        self.ties += scores.count(scores[index]) > 1
        return index

    def evidence(self):
        return {
            "calls": self.calls,
            "samples": self.samples,
            "passed": self.passed,
            "mixed": self.mixed,
            "decisions": self.decisions,
            "scores": self.scores,
            "ties": self.ties,
            "inner_sha256": self.inner.hexdigest(),
            "final_sha256": self.final.hexdigest(),
        }


def play(first, scorer=None, *, audit=True, setup_start=None):
    require(first in STARTS, "batch")
    trajectory = sha256()
    modes = Counter()
    samples, games = [], []
    with ExitStack() as stack:
        if audit:
            observer = Observer(scorer if scorer is not None else stronger._scored)
            stack.enter_context(patch.object(stronger, "_scored", observer.record))
            stack.enter_context(patch.object(strategy, "_max", observer.choose))
        elif scorer is not None:
            stack.enter_context(patch.object(stronger, "_scored", scorer))
        setup = clock() - setup_start if setup_start is not None else None
        for seed in range(first, first + DEALS):
            state = deal(seed)
            for step in range(1, 62):
                begin = clock()
                view = View.from_state(state)
                index, mode = strategy.choose(view, "v4plain")
                require(type(index) is int and 0 <= index < len(view.actions), "illegal choice")
                state = state.play(view.actions[index])
                samples.append(clock() - begin)
                modes[mode] += 1
                trajectory.update(repr((seed, view, mode, index, state)).encode())
                if state.winner is not None:
                    require(sum(state.scores) == 0, "settlement")
                    games.append({"seed": seed, "steps": step, "scores": list(state.scores)})
                    trajectory.update(repr(state.scores).encode())
                    break
            else:
                raise ValueError("turn bound")
    report = {
        "first": first,
        "games": games,
        "modes": dict(modes),
        "trace_sha256": trajectory.hexdigest(),
    }
    if audit:
        require(observer.decisions + modes["forced"] == len(samples), "missing decision")
        report.update(observer.evidence())
    else:
        report["timing"] = timing(samples)
    if setup_start is not None:
        report["setup_ns"] = setup
    return report
