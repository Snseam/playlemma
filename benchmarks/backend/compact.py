"""Offline PP45 V8 replay. Only the two integer means in decide are replaceable."""

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import monotonic, perf_counter_ns
from unittest.mock import patch

from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.inventory import PP, ROOT, inventory
from benchmarks.backend.uniform import Uniform

FIRST, COUNT = 92011001, 4
CASES = {f"v8/worlds-{n}": n for n in (0, 8, 16, 20)}
MODEL = "v8-6.bin"
ASSET = PP + "compact_data/" + MODEL
MODEL_SHA256 = "cf2234283c513bd4fa18b71ee6df2d83fd9f82f330846a2127ce89d1da9f63a1"
PLAYER = ROOT / PP / "compact/cache/player.so"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_asset(census, case):
    require(case in CASES, "unknown V8 budget")
    (row,) = (r for r in census["policies"] if r["id"] == "pp45/" + case)
    asset = census["assets"][ASSET]
    require(
        row["entrypoint"] == PP + "compact/policy.py:decide"
        and row["assets"] == [ASSET]
        and not row["external"]
        and not row["asset_issues"]
        and asset["integrity"] == "verified"
        and asset["sha256"] == MODEL_SHA256
        and set(asset["pins"].values()) == {MODEL_SHA256},
        "unverified V8 model",
    )


def check_model(model):
    from compact import policy

    require(
        type(model) is policy.Player
        and Path(model.lib._name) == PLAYER
        and sha256(bytes(model.params)).hexdigest() == MODEL_SHA256,
        "wrong loaded V8 model",
    )


class Probe:
    """Trace one decision. Keep the real lists alive and match them by identity."""

    def __init__(self, model, cpu=None):
        self.model, self.cpu = model, cpu
        self.raw = None
        self.rows = ()
        self.means = []
        self.native = ()

    @contextmanager
    def instrument(self):
        from compact import policy

        network = policy.network

        def observed(name):
            require(name == MODEL and network(name) is self.model, "unexpected model")
            return self

        require(policy.fmean is fmean, "unexpected mean implementation")
        with patch.object(policy, "network", observed), patch.object(policy, "fmean", self.mean):
            yield

    def infer(self, view, hands, top):
        require(self.raw is None, "multiple inferences in one decision")
        result = self.model.infer(view, hands, top)
        q, rows, _ = result
        require(
            len(q) == len(view.actions)
            and all(type(x) is float and math.isfinite(x) for x in q)
            and list(rows) == sorted(range(len(q)), key=lambda i: -q[i])[:top],
            "invalid V8 shortlist",
        )
        # Rejection sampling and one-card enumeration need not use the nominal budget.
        width = len(hands)
        for points, signs in rows.values():
            require(
                type(points) is type(signs) is list
                and len(points) == len(signs) == width
                and all(type(x) is int and abs(x) <= 100 for x in points)
                and all(type(x) is int and x in (-1, 1) for x in signs),
                "invalid integer rollout",
            )
        self.raw = (hands, bits(q), tuple(rows.items()))
        if width:
            self.rows = tuple(row for pair in rows.values() for row in pair)
            require(len(set(map(id, self.rows))) == len(self.rows), "aliased rollout")
        return result

    def reduce(self):
        width = len(self.rows[0])
        names = tuple(str(i) for i, _ in self.raw[2])
        weights = [1] * width
        results = self.cpu.solve_batch([(k, names, weights, self.rows[k::2]) for k in (0, 1)])
        require(len(results) == 2, "wrong channel count")
        for result in results:
            require(
                type(result.denominator) is int
                and result.denominator == width
                and len(result.numerators) == len(names)
                and all(type(x) is int for x in result.numerators),
                "invalid native reduction",
            )
        points, signs = results
        return tuple(
            x / width
            for pair in zip(points.numerators, signs.numerators, strict=True)
            for x in pair
        )

    def mean(self, data, *args, **kwargs):
        if args or kwargs or not any(data is row for row in self.rows):
            return fmean(data, *args, **kwargs)
        index = len(self.means)
        require(index < len(self.rows) and data is self.rows[index], "unexpected mean order")
        if self.cpu is None:
            value = fmean(data)
        else:
            if not self.native:
                self.native = self.reduce()
            value = self.native[index]
        self.means.append(value)
        return value

    def verify(self, original):
        require(self.raw == original.raw, "inference or sampled hands differ")
        require(
            len(self.native) == len(self.rows) == len(self.means) == len(original.means)
            and bits(self.means) == bits(original.means),
            "missing or changed V8 mean",
        )


def compare(case, model, cpu):
    from compact import policy
    from pp45.engine import deal
    from pp45.player import View

    worlds = CASES[case]
    times = {"original": [], "candidate": []}
    games = []
    calls = batches = means = cells = 0
    for seed in range(FIRST, FIRST + COUNT):
        state = deal(seed)
        steps = 0
        while state.winner is None:
            probes = {"original": Probe(model), "candidate": Probe(model, cpu)}
            decisions = []
            for side in times if seed % 2 else reversed(times):
                with probes[side].instrument():
                    start = perf_counter_ns()
                    view = View.from_state(state)
                    index = policy.decide(view, worlds=worlds)
                    require(type(index) is int and 0 <= index < len(view.actions), "illegal action")
                    after = state.play(view.actions[index])
                    times[side].append(perf_counter_ns() - start)
                decisions.append((index, after))
            candidate = probes["candidate"]
            candidate.verify(probes["original"])
            calls += candidate.raw is not None
            batches += bool(candidate.native)
            means += len(candidate.means)
            cells += sum(map(len, candidate.rows))
            require(decisions[0] == decisions[1], f"trajectory mismatch {case}/{seed}/{steps}")
            state = decisions[0][1]
            steps += 1
        require(state.scores == decisions[1][1].scores, "settlement mismatch")
        games.append({"seed": seed, "steps": steps, "winner": state.winner, "scores": state.scores})
    require(calls > 0 and bool(batches) == bool(worlds), "unexpected V8 coverage")
    return {
        "player": "pp45/" + case,
        "games": games,
        "infer_calls": calls,
        "native_batches": batches,
        "verified_means": means,
        "cells": cells,
        "timing_ns": times,
        "coverage": "partial" if batches else "unchanged",
    }


def worker(case, library):
    from chalkstub.cpu import NativeCPU
    from challenge import student
    from compact import policy

    validate_asset(inventory(), case)
    pins = json.loads((ROOT / PP / "SHA256SUMS.json").read_bytes())
    for module, path in ((policy, "compact/policy.py"), (student, "challenge/student.py")):
        file = ROOT / PP / path
        require(
            Path(module.__file__).resolve() == file and digest(file) == pins[path], "source drift"
        )
    require(
        policy.OUT / MODEL == ROOT / ASSET
        and policy.CACHE / "player.so" == PLAYER
        and PLAYER.resolve() == PLAYER,
        "unexpected player location",
    )
    hashes = digest(library), digest(PLAYER)
    model = policy.network(MODEL)
    check_model(model)
    report = compare(case, model, Uniform(NativeCPU(library)))
    check_model(model)
    require(digest(ROOT / ASSET) == MODEL_SHA256, "weight drift")
    require(hashes == (digest(library), digest(PLAYER)), "library drift")
    return dict(
        report, assets={ASSET: MODEL_SHA256}, library_sha256=hashes[0], player_sha256=hashes[1]
    )


def evaluate(library):
    deadline = monotonic() + 120
    hashes = digest(library), digest(PLAYER)
    trials = []
    for case in CASES:
        command = [
            sys.executable,
            "-B",
            "-m",
            "benchmarks.backend.compact",
            "--library",
            str(library),
            "--case",
            case,
        ]
        trial = json.loads(subprocess.check_output(command, timeout=deadline - monotonic()))
        require(
            trial["player"] == "pp45/" + case
            and (trial["library_sha256"], trial["player_sha256"]) == hashes
            and trial["assets"] == {ASSET: MODEL_SHA256},
            "worker identity mismatch",
        )
        trials.append(trial)
    require(hashes == (digest(library), digest(PLAYER)), "library drift")
    return {
        "schema": "playlemma.pp45-compact/v1",
        "equivalence": "pass",
        "library_sha256": hashes[0],
        "player_sha256": hashes[1],
        "players": trials,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "scope": "V8 integer rollout means only. Paired steps include observers and shared warm "
        "caches. No performance or strength inference.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    if args.case:
        signal.alarm(120)
    try:
        report = worker(args.case, args.library) if args.case else evaluate(args.library)
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        # A shared error log must not include command lines or local library paths.
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(report, sort_keys=True, allow_nan=False))
