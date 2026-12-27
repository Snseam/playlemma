"""Offline-only checks of equal-weight reductions inside frozen PP45 players."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from arena.pp45_match import GOALS, PLAYERS, View, deal, player
from benchmarks.backend.uniform import Uniform

FIRST, COUNT = 92005001, 4


class Observer:
    """Never redirect a generator, posterior-weighted sum or unrelated Python list."""

    def __init__(self, cpu):
        self.cpu = Uniform(cpu)
        self.records = []
        self.calls = self.sums = self.cells = 0

    def capture(self, rows):
        if rows:
            self.records.append((rows, {}))
        return rows

    def reduce(self, values, *args, **kwargs):
        if self.records and not args and not kwargs and type(values) is list:
            rows, mapping = self.records[-1]
            if any(values is row for pair in rows for row in pair):
                if not mapping:
                    weights = [1] * len(values)
                    names = tuple(map(str, range(len(rows))))
                    results = self.cpu.solve_batch(
                        [(i, names, weights, channel) for i, channel in enumerate(zip(*rows))]
                    )
                    for index, result in enumerate(results):
                        for pair, total in zip(rows, result.numerators, strict=True):
                            mapping[id(pair[index])] = total
                    self.calls += 1
                    self.cells += len(values) * len(names) * 2
                self.sums += 1
                return mapping[id(values)]
        return sum(values, *args, **kwargs)

    def verify(self):
        for rows, mapping in self.records:
            if mapping and any(mapping[id(row)] != sum(row) for pair in rows for row in pair):
                raise ValueError("changed a continuation sum")
        self.records.clear()


def hook(original, observer):
    def evaluate(*args, **kwargs):
        return observer.capture(original(*args, **kwargs))

    return evaluate


@contextmanager
def instrument(observer, extra_modules=()):
    from v11 import fast11
    from v11 import policy as earlier
    from v12 import accelerator
    from v12 import policy as later

    # Module-local lookups only. Restore both factories even on a failed check.
    with ExitStack() as stack:
        for module in (earlier, later, *extra_modules):
            stack.enter_context(patch.object(module, "sum", observer.reduce, create=True))
        for cls in (fast11.Fast, accelerator.Fast):
            stack.enter_context(patch.object(cls, "evaluate", hook(cls.evaluate, observer)))
        yield


def compare(name, cpu, *, actor=None, extra_modules=()):
    if actor is None:
        actor = player(name)
    observer = Observer(cpu)
    times = {"original": [], "candidate": []}
    games = []
    for seed in range(FIRST, FIRST + COUNT):
        state = deal(seed)
        count = 0
        while state.winner is None:
            decisions = []
            for side in times if seed % 2 else reversed(times):

                def step(side=side, state=state):
                    start = perf_counter_ns()
                    view = View.from_state(state)
                    index = actor(view)
                    if not 0 <= index < len(view.actions):
                        raise ValueError("invalid action")
                    after = state.play(view.actions[index])
                    times[side].append(perf_counter_ns() - start)
                    return index, after

                if side == "candidate":
                    with instrument(observer, extra_modules):
                        decision = step()
                    observer.verify()
                else:
                    decision = step()
                decisions.append(decision)
            if decisions[0] != decisions[1]:
                raise ValueError(f"decision mismatch at {name}/{seed}/{count}")
            state = decisions[0][1]
            count += 1
        games.append({"seed": seed, "steps": count, "scores": state.scores})
    return {
        "player": name,
        "games": games,
        "native_batches": observer.calls,
        "integer_sums": observer.sums,
        "cells": observer.cells,
        "timing_ns": times,
        "coverage": "partial" if observer.calls else "unchanged",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    args = parser.parse_args()
    from chalkstub.cpu import NativeCPU

    backend = NativeCPU(args.library)
    players = [compare(name, backend) for name in PLAYERS if name not in GOALS]
    if not all(
        any(p["player"] == name and p["native_batches"] for p in players)
        for name in ("v11", "deep")
    ):
        raise ValueError("no real V11 or deep backend coverage")
    print(
        json.dumps(
            {
                "schema": "playlemma.pp45-arena/v1",
                "players": players,
                "library_sha256": sha256(args.library.read_bytes()).hexdigest(),
                "scope": "fixed self-play trajectories, paired per step, shared warm caches, no strength inference",
            },
            sort_keys=True,
        )
    )
