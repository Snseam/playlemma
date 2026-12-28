"""Explicitly opt into the reviewed, hash-locked AI7 heuristic, offline only."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock
from unittest.mock import patch

from benchmarks.backend.choices import Chooser
from benchmarks.backend.danzero_trial import peak
from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.external_audit import GD, declarations
from benchmarks.guandan.frontier import external
from projects.guandan.game import deal
from research.guandan import guard

FIRST = 92123001
COUNT = 13
SOURCE = "competition/mysolve.py"
PIN = "eb48e088fb2ae9ea196301df0378f21b025ffb7d3d68358f17301b2ad7ab0ecb"


def load(source):
    # Never import a file from a data cache. Copy only these reviewed bytes
    # to a fresh code directory without adjacent import or bytecode files.
    data = source.read_bytes()
    pins = declarations()[1][GD + SOURCE]
    require(set(pins.values()) == {PIN} == {sha256(data).hexdigest()}, "wrong AI7 source")
    with TemporaryDirectory() as tmp, patch.object(external, "CACHE", Path(tmp)):
        path = Path(tmp) / SOURCE
        path.parent.mkdir()
        path.write_bytes(data)
        return external.AI7()


def step(state, base, safe, chooser):
    scores = []

    def maximum(values):
        # The last line is act_score.index(max(act_score)). Leave all card
        # valuation maxima alone. The adapter still resolves duplicate ties.
        if sys._getframe(1).f_locals.get("act_score") is not values:
            return max(values)
        scores.append(bits(values))
        return max(values) if chooser is None else values[chooser.pick(values)]

    start = clock()
    with patch.dict(base.solve.__globals__, {"max": maximum}):
        obs = state.observe()
        proposal = base(obs)
        index = guard.correct(obs, proposal) if safe else proposal
        after = state.play(index)
    elapsed = clock() - start
    require(len(scores) == int(len(obs.moves) > 1), "AI7 comparison count")
    return (scores, proposal, index, after), elapsed


def compare(base, cpu, safe):
    chooser = Chooser(cpu)
    times = {"original": [], "candidate": []}
    games = []
    player = guard.Guard(base) if safe else base
    for i in range(COUNT):
        state = deal(FIRST + i, i + 2)
        trace, ranks = sha256(), sha256()
        steps = eligible = changes = 0
        before = chooser.calls
        while state.turn is not None:
            require(steps < 440, "GD limit")
            results = {}
            for key in times if i % 2 == 0 else reversed(times):
                result, ns = step(state, base, safe, chooser if key == "candidate" else None)
                results[key] = result
                times[key].append(ns)
            require(results["original"] == results["candidate"], "AI7 differential")
            scores, proposal, move, after = results["candidate"]
            obs = state.observe()
            require(player(obs) == move and state.play(move) == after, "unmodified policy")
            eligible += safe and guard.applicable(obs)
            changes += move != proposal
            trace.update(repr((proposal, move, after)).encode())
            for raw in scores:
                ranks.update(raw)
            state = after
            steps += 1
        require(sum(state.scores) == 0, "GD settlement")
        games.append(
            {
                "seed": FIRST + i,
                "level": i + 2,
                "steps": steps,
                "native_calls": chooser.calls - before,
                "guard_eligible": eligible,
                "guard_changes": changes,
                "order": state.order,
                "scores": state.scores,
                "trace_sha256": trace.hexdigest(),
                "scores_sha256": ranks.hexdigest(),
            }
        )
    require(chooser.calls > 0, "no comparison")
    return {
        "id": "guandan/AI7/" + ("safe" if safe else "default"),
        "games": games,
        "native_calls": chooser.calls,
        "keys": chooser.cells,
        "ties": chooser.ties,
        "timing": {k: timing(v) for k, v in times.items()},
        "decision": "retain_original",
    }


def run(source, library):
    from chalkstub.cpu import NativeCPU

    start = clock()
    pin = sha256(library.read_bytes()).hexdigest()
    base, cpu = load(source), NativeCPU(library)
    trials = [compare(base, cpu, safe) for safe in (False, True)]
    require(pin == sha256(library.read_bytes()).hexdigest(), "CPU library drift")
    elapsed, rss = clock() - start, peak()
    require(0 < elapsed <= 180 * 10**9 and 0 < rss <= 512 * 1024**2, "resource limit")
    return {
        "schema": "playlemma.ai7-order/v1",
        "source_sha256": PIN,
        "library_sha256": pin,
        "scope": "final_argmax_only",
        "elapsed_ns": elapsed,
        "peak_rss_bytes": rss,
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.library), allow_nan=False, sort_keys=True))
