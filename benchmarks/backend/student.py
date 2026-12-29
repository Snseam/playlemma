"""Offline PP45 V5–V7 replay. Only Student.choose's integer fmeans may change."""

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend import compact
from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.inventory import PP, ROOT, inspect_asset, inventory
from benchmarks.backend.uniform import Uniform

FIRST, COUNT, TIMEOUT = 92016001, 4, 180
V7 = "v7/default"
CASES = {"v5/default": "student-8.bin", "v6/default": "v6-4.bin", V7: "v6-4.bin"}
ARCHIVE = PP + "SHA256SUMS.json"
CACHE = ROOT / PP / "challenge/cache"
STUDENT, POSTERIOR = CACHE / "student.so", CACHE / "posterior.so"


def validate_asset(census, case, assets):
    """Read only the selected file from the supplied root. Both pins are local."""
    path = PP + "challenge_data/" + CASES[case]
    entry = "agent.py:Agent" if case == V7 else "student.py:Student"
    (row,) = (r for r in census["policies"] if r["id"] == "pp45/" + case)
    asset = census["assets"][path]
    pins = asset["pins"]
    require(
        row["entrypoint"] == PP + "challenge/" + entry
        and row["assets"] == [path]
        and not row["external"]
        and asset["integrity"] in ("missing", "verified")
        and set(pins) == {"manifests/assets.json", ARCHIVE}
        and len(set(pins.values())) == 1,
        "unverified student configuration",
    )
    require(
        inspect_asset(assets, path, pins)["integrity"] == "verified",
        "wrong student file",
    )
    return path, pins[ARCHIVE]


def check_sources():
    from challenge import agent, student
    from phase2 import late
    from pp45 import belief, engine, forecast, oracle, player

    pins = json.loads((ROOT / ARCHIVE).read_bytes())
    for module in (agent, student, late, belief, engine, forecast, oracle, player):
        path = module.__name__.replace(".", "/") + ".py"
        file = ROOT / PP / path
        require(
            Path(module.__file__).resolve() == file and compact.digest(file) == pins[path],
            "source drift",
        )


def libraries(library):
    require(
        STUDENT.resolve() == STUDENT and POSTERIOR.resolve() == POSTERIOR,
        "unexpected cache",
    )
    return {
        "library_sha256": compact.digest(library),
        "student_sha256": compact.digest(STUDENT),
        "posterior_sha256": compact.digest(POSTERIOR),
    }


def check_model(model, case, pin):
    from challenge import agent, student

    require(
        type(model) is (agent.Agent if case == V7 else student.Student)
        and student.Student.current is model
        and Path(model.lib._name) == STUDENT
        and (case != V7 or Path(model.prob._name) == POSTERIOR)
        and sha256(bytes(model.params)).hexdigest() == pin,
        "unexpected loaded student",
    )


class Probe(compact.Probe):
    """Observe the real ranking keys, including nonwinning actions and V7 weights."""

    def __init__(self, actor, cpu=None):
        # Save the bound method before installing the per-instance observer.
        super().__init__(SimpleNamespace(infer=actor.infer), cpu)
        self.actor = actor
        self.scores = []
        self.posterior = None
        self.raw_cells = self.network_scores = 0

    def infer(self, view, hands, top):
        result = super().infer(view, hands, top)
        self.network_scores = len(result[0])
        self.raw_cells = sum(map(len, self.rows))
        return result

    def maximum(self, *args, key=None):
        if key is None:
            return max(*args)

        def observed(i):
            score = key(i)
            values = score if isinstance(score, tuple) else (score,)
            require(all(map(math.isfinite, values)), "invalid selection score")
            self.scores.append((i, bits(values)))
            return score

        return max(*args, key=observed)

    @contextmanager
    def instrument(self):
        from challenge import agent, student

        require(student.fmean is fmean, "unexpected mean implementation")
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.actor, "infer", self.infer))
            stack.enter_context(patch.object(student, "fmean", self.mean))
            stack.enter_context(patch.object(student, "max", self.maximum, create=True))
            if isinstance(self.actor, agent.Agent):
                weights = self.actor.weights

                def observed(view, hands, *args):
                    require(
                        self.raw is not None
                        and hands is self.raw[0]
                        and self.rows
                        and not self.means,
                        "unexpected posterior inputs",
                    )
                    # Even an initially uniform posterior uses Agent's floating-point sum.
                    # Keep the raw rows for verification but disarm the integer reducer.
                    self.rows = ()
                    result = weights(view, hands, *args)
                    require(
                        len(result) == len(hands)
                        and all(math.isfinite(x) and x >= 0 for x in result),
                        "invalid posterior",
                    )
                    self.posterior = bits(result)
                    return result

                stack.enter_context(patch.object(self.actor, "weights", observed))
                stack.enter_context(patch.object(agent, "max", self.maximum, create=True))
            yield

    def verify(self, original):
        require(self.posterior == original.posterior, "posterior mismatch")
        require(self.scores == original.scores, "selection score mismatch")
        if self.raw is not None:
            hands, _, rows = self.raw
            expected = [i for i, _ in rows] if hands else list(range(self.network_scores))
            require([i for i, _ in self.scores] == expected, "incomplete scoring")
        super().verify(original)


def compare(case, actor, cpu):
    from pp45.engine import deal
    from pp45.player import View

    times = {"original": [], "candidate": []}
    games = []
    calls = batches = means = cells = posterior = 0
    raw_cells = network_scores = scores = 0
    for seed in range(FIRST, FIRST + COUNT):
        state = deal(seed)
        steps = 0
        trace = sha256()
        while state.winner is None:
            probes = {"original": Probe(actor), "candidate": Probe(actor, cpu)}
            decisions = []
            for side in times if seed % 2 else reversed(times):
                with probes[side].instrument():
                    start = perf_counter_ns()
                    view = View.from_state(state)
                    index = actor.choose(view)
                    require(
                        type(index) is int and 0 <= index < len(view.actions),
                        "illegal action",
                    )
                    move = view.actions[index]
                    after = state.play(move)
                    times[side].append(perf_counter_ns() - start)
                decisions.append((index, move, after))
            candidate = probes["candidate"]
            candidate.verify(probes["original"])
            calls += candidate.raw is not None
            posterior += candidate.posterior is not None
            raw_cells += candidate.raw_cells
            network_scores += candidate.network_scores
            scores += len(candidate.scores)
            batches += bool(candidate.native)
            means += len(candidate.means)
            cells += sum(map(len, candidate.rows))
            require(
                decisions[0] == decisions[1],
                f"trajectory mismatch {case}/{seed}/{steps}",
            )
            trace.update(
                repr((decisions[0], candidate.raw, candidate.posterior, candidate.scores)).encode()
            )
            state = decisions[0][-1]
            steps += 1
        require(
            state.scores == decisions[1][-1].scores and sum(state.scores) == 0,
            "settlement",
        )
        games.append(
            {
                "seed": seed,
                "steps": steps,
                "winner": state.winner,
                "scores": state.scores,
                "trace_sha256": trace.hexdigest(),
            }
        )
    require(
        0 < batches + posterior <= calls and bool(posterior) == (case == V7),
        "unexpected student coverage",
    )
    return {
        "player": "pp45/" + case,
        "games": games,
        "infer_calls": calls,
        "posterior_calls": posterior,
        "raw_cells": raw_cells,
        "network_scores": network_scores,
        "verified_scores": scores,
        "native_batches": batches,
        "verified_means": means,
        "cells": cells,
        "timing_ns": times,
        "coverage": "partial" if batches else "unchanged",
    }


def worker(case, library, assets):
    from chalkstub.cpu import NativeCPU
    from challenge import agent, student

    check_sources()
    path, pin = validate_asset(inventory(), case, assets)
    hashes = libraries(library)
    actor = (agent.Agent if case == V7 else student.Student)(assets / path)
    check_model(actor, case, pin)
    report = compare(case, actor, Uniform(NativeCPU(library)))
    check_model(actor, case, pin)
    require(compact.digest(assets / path) == pin, "weight drift")
    require(libraries(library) == hashes, "library drift")
    return dict(report, assets={path: pin}, **hashes)


def evaluate(library, assets):
    start = perf_counter_ns()
    deadline = start + TIMEOUT * 10**9
    hashes = libraries(library)
    census = inventory()
    trials = []
    for case in CASES:
        path, pin = validate_asset(census, case, assets)
        command = [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "benchmarks.backend.student",
            "--library",
            str(library),
            "--assets",
            str(assets),
            "--case",
            case,
        ]
        trial = json.loads(
            subprocess.check_output(command, timeout=(deadline - perf_counter_ns()) / 1e9)
        )
        require(
            trial["player"] == "pp45/" + case
            and all(trial[key] == value for key, value in hashes.items())
            and trial["assets"] == {path: pin},
            "worker identity mismatch",
        )
        trials.append(trial)
    require(
        libraries(library) == hashes and perf_counter_ns() <= deadline,
        "library drift or timeout",
    )
    return {
        "schema": "playlemma.pp45-student/v1",
        "equivalence": "pass",
        **hashes,
        "players": trials,
        "elapsed_ns": perf_counter_ns() - start,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "scope": "Student.choose integer means only. V7 posterior sums unchanged. Paired steps "
        "include observers and shared caches. Diagnostic timings only, no strength inference.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        library, assets = args.library.resolve(), args.assets.resolve()
        if args.case:
            signal.alarm(TIMEOUT)
            report = worker(args.case, library, assets)
        else:
            report = evaluate(library, assets)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps({"verdict": "error", "error": type(exc).__name__}),
            file=sys.stderr,
        )
        raise SystemExit(2) from None
