"""Confirm PP45 net1/net2 timing with fresh processes and held-out deals."""

import argparse
import json
import platform
import resource
import subprocess
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from phase2 import strategy, value
from pp45.engine import deal
from pp45.player import View

from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.phase2 import Probe, model_hashes

SEEDS = (92008001, 92009001)
DEALS = 16
NETWORKS = ("net1", "net2")


def worker(name, seed, library):
    from contextlib import nullcontext

    require(seed in SEEDS and name in NETWORKS, "unregistered trial")
    pins = model_hashes()
    probe = None
    if library is not None:
        from chalkstub.dense import NativeTanh

        # Only the selected value model can run. Any other scoring path fails.
        probe = Probe(partial(NativeTanh, library), None)
    samples, trajectory, audits = [], sha256(), []
    choices = 0
    with probe.instrument() if probe else nullcontext():
        for offset in range(DEALS):
            state = deal(seed + offset)
            while state.winner is None:
                start = perf_counter_ns()
                view = View.from_state(state)
                index, mode = strategy.choose(view, name)
                require(type(index) is int and 0 <= index < len(view.actions), "illegal action")
                state = state.play(view.actions[index])
                samples.append(perf_counter_ns() - start)
                require(mode == ("forced" if len(view.actions) == 1 else name), "wrong mode")
                choices += mode == name
                trajectory.update(repr((offset, mode, index, state)).encode())
                if probe and probe.checks:
                    require(mode == name and len(probe.checks) == 1, "unexpected invocation")
                    audits.append((probe.checks, view))
                    probe.checks = []
    # No reference scoring or oracle-side feature caching between measured moves.
    cache = (probe.cached if probe else value.predictions).cache_info()
    require(cache.misses + cache.hits == choices, "decision did not reach the scorer")
    if probe:
        require(cache.misses == len(audits), "unverified prediction")
        for checks, view in audits:
            probe.checks = checks
            probe.verify(name, name, view)
        require(probe.calls["value"] > 0 and probe.calls["discarded"] == 0, "no useful scores")
    require(model_hashes() == pins, "model drift")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "name": name,
        "seed": seed,
        "deals": DEALS,
        "steps": len(samples),
        "choices": choices,
        "trajectory_sha256": trajectory.hexdigest(),
        "timing": timing(samples),
        "model_sha256": pins[f"phase2_data/value_{name[-1]}.json"],
        "native_calls": len(audits),
        "verified_scores": probe.rows["value"] if probe else 0,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


def evaluate_pair(original, candidate):
    for key in ("name", "seed", "deals", "steps", "choices", "trajectory_sha256", "model_sha256"):
        require(original[key] == candidate[key], f"{key} mismatch")
    require(
        original["native_calls"] == 0
        and 0 < candidate["native_calls"] <= candidate["choices"]
        and candidate["verified_scores"] >= 2 * candidate["native_calls"],
        "missing score audit",
    )
    ratios = {
        key: candidate["timing"][key] / original["timing"][key] for key in ("total_ns", "p99_ns")
    }
    met = (
        ratios["total_ns"] <= 0.9
        and ratios["p99_ns"] <= 1.1
        and max(original["peak_rss_bytes"], candidate["peak_rss_bytes"]) <= 512 * 1024**2
    )
    return {
        "original": original,
        "candidate": candidate,
        "ratios": ratios,
        "verdict": "pass" if met else "hold",
    }


def run(library):
    digest = sha256(library.read_bytes()).hexdigest()
    trials = []
    for name in NETWORKS:
        for seed in SEEDS:
            results = {}
            order = ("original", "candidate")
            for path in order if seed == SEEDS[0] else reversed(order):
                command = [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.backend.value_trial",
                    "--worker",
                    name,
                    "--seed",
                    str(seed),
                ]
                if path == "candidate":
                    command += ["--library", str(library)]
                results[path] = json.loads(subprocess.check_output(command, timeout=180))
            trials.append(evaluate_pair(**results))
    require(sha256(library.read_bytes()).hexdigest() == digest, "library drift")
    return {
        "schema": "playlemma.pp45-value/v1",
        "equivalence": "pass",
        "scope": "Independent processes, first load, view through play, no strength inference",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "library_sha256": digest,
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--worker", choices=NETWORKS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.worker:
        data = worker(args.worker, args.seed, args.library)
    else:
        if not args.library:
            parser.error("a trusted --library is required for replay")
        data = run(args.library)
    print(json.dumps(data, allow_nan=False, sort_keys=True))
