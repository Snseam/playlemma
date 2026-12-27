"""Measure GD108 V7 in separate processes so opponents cannot warm one another's caches."""

import argparse
import json
import math
import platform
import resource
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from benchmarks.backend import initiative as replay
from benchmarks.backend.doudizhu import bits, require, timing

SEEDS = (92013001, 92014001)
DEALS = 8
TIMEOUT = 180


def worker(case, seed, path, library):
    require(case in replay.CASES and seed in SEEDS, "unknown case")
    if library:
        from chalkstub.forest import NativeForest

    # Both paths load the same Python policy classes before timing.
    replay._actor(case, {})
    start = perf_counter_ns()
    model = replay.load(path)
    original = replay.initiative.predict
    if library:
        forest = NativeForest(
            library, len(replay.initiative.FEATURES), model["bias"], model["trees"]
        )
    setup = perf_counter_ns() - start
    samples, trace = [], sha256()
    scores = []

    def score(bound, row):
        require(bound is model, "model changed")
        if library:
            (value,) = forest.predict([row])
        else:
            value = original(model, row)
        require(type(value) is float and math.isfinite(value), "bad score")
        scores.append((row, value))
        return value

    calls = 0
    with patch.object(replay.initiative, "predict", score):
        for i in range(DEALS):
            state = replay.deal(seed + i, 2 + i)
            teams = (replay._actor(case, model), replay._actor(case, model))
            while state.turn is not None:
                start = perf_counter_ns()
                obs = state.observe()
                index = teams[obs.seat % 2](obs)
                require(type(index) is int and 0 <= index < len(obs.moves), "illegal action")
                state = state.play(index)
                samples.append(perf_counter_ns() - start)
                trace.update(repr((i, index, state)).encode())
                trace.update(bits((len(scores),)))
                for row, value in scores:
                    trace.update(bits((*row, value)))
                calls += len(scores)
                scores.clear()
            trace.update(bits(state.scores))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "id": "guandan/v7/" + case,
        "seed": seed,
        "deals": DEALS,
        "model_sha256": replay.PIN,
        "library_sha256": sha256(library.read_bytes()).hexdigest() if library else None,
        "trace_sha256": trace.hexdigest(),
        "calls": calls,
        "steps": len(samples),
        "setup_ns": setup,
        "timing": timing(samples),
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


def evaluate_pair(original, candidate, library_id):
    for key in ("id", "seed", "deals", "trace_sha256", "calls", "steps", "model_sha256"):
        require(original[key] == candidate[key], "V7 mismatched " + key)
    require(
        original["library_sha256"] is None and candidate["library_sha256"] == library_id,
        "V7 backend identity mismatch",
    )
    totals = []
    for row in (original, candidate):
        values = row["timing"]["samples_ns"]
        require(
            row["model_sha256"] == replay.PIN
            and row["deals"] == DEALS
            and 0 < row["calls"] <= row["steps"] == len(values)
            and all(type(v) is int and v > 0 for v in values)
            and row["setup_ns"] > 0
            and row["timing"] == timing(values)
            and row["peak_rss_bytes"] > 0,
            "invalid V7 timing or missing score audit",
        )
        totals.append(row["setup_ns"] + sum(values))
    total = totals[1] / totals[0]
    tail = candidate["timing"]["p99_ns"] / original["timing"]["p99_ns"]
    met = (
        total <= 0.9
        and tail <= 1.1
        and max(original["peak_rss_bytes"], candidate["peak_rss_bytes"]) <= 512 * 1024**2
    )
    return {
        "original": original,
        "candidate": candidate,
        "total_ratio": total,
        "p99_ratio": tail,
        "verdict": "pass" if met else "hold",
    }


def run(path, library):
    library_id = sha256(library.read_bytes()).hexdigest()
    trials = []
    for case in replay.CASES:
        for seed in SEEDS:
            results = {}
            order = ("original", "candidate")
            for side in order if seed == SEEDS[0] else reversed(order):
                cmd = [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.backend.initiative_trial",
                    "--worker",
                    case,
                    "--model",
                    str(path),
                    "--seed",
                    str(seed),
                ]
                if side == "candidate":
                    cmd += ["--library", str(library)]
                results[side] = json.loads(subprocess.check_output(cmd, timeout=TIMEOUT))
            trials.append(evaluate_pair(**results, library_id=library_id))
    require(sha256(library.read_bytes()).hexdigest() == library_id, "library drift")
    return {
        "schema": "playlemma.initiative-trial/v1",
        "equivalence": "pass",
        "library_sha256": library_id,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "trials": trials,
        "scope": "V7 isolated processes, setup plus observe to play, no strength inference",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=replay.ROOT / replay.MODEL)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--worker", choices=replay.CASES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.worker:
        result = worker(args.worker, args.seed, args.model, args.library)
    else:
        if not args.library:
            parser.error("expected a trusted --library")
        result = run(args.model, args.library)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
