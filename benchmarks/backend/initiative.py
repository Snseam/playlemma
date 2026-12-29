"""Offline GD108 V7 replay. Replace only the frozen initiative tree ensemble."""

import argparse
import json
import math
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.inventory import ROOT
from projects.guandan.game import deal
from research.guandan import initiative

MODEL = "benchmarks/guandan/initiative/model.json"
PIN = "4f739f92e1cf96490a7409153f8a15f74a9b467596ab651377ee32cbcaf3c558"
CASES = ("initiative", "take", "lead", "regain", "keep", "once")
FIRST, COUNT = 92012001, 4
BUDGET_NS = 120_000_000_000


def load(path):
    raw = path.read_bytes()
    protocol = json.loads((ROOT / MODEL).with_name("protocol.json").read_bytes())
    require(
        sha256(raw).hexdigest() == PIN == protocol["definition"]["sha256"][MODEL],
        "wrong V7 weights or protocol",
    )
    model = json.loads(raw)
    require(
        model["features"] == list(initiative.FEATURES) and len(model["trees"]) == 66,
        "V7 feature or tree drift",
    )
    return model


def _actor(case, model):
    # These imports are optional for checking archived evidence without NumPy.
    from benchmarks.guandan.continuation.match import Actor
    from benchmarks.guandan.firstkeep.arena import Once
    from benchmarks.guandan.lead.match import Candidate as Lead
    from benchmarks.guandan.regain.match import Candidate as Regain
    from benchmarks.guandan.takeover.policy import Take
    from research.guandan import continuation

    v7 = initiative.Player(model)
    if case == "initiative":
        return v7
    if case == "keep":
        return Actor(v7, continuation.choose)
    return {"take": Take, "lead": Lead, "regain": Regain, "once": Once}[case](v7)


def _step(state, teams, model, predict):
    trace = []

    def score(bound, values):
        require(bound is model, "V7 weights changed")
        start = perf_counter_ns()
        value = predict(values)
        latency = perf_counter_ns() - start
        require(type(value) is float and math.isfinite(value), "invalid V7 score")
        trace.append((values, value, latency))
        return value

    with patch.object(initiative, "predict", score):
        start = perf_counter_ns()
        obs = state.observe()
        index = teams[obs.seat % 2](obs)
        require(type(index) is int and 0 <= index < len(obs.moves), "illegal move")
        after = state.play(index)
        elapsed = perf_counter_ns() - start
    return index, after, trace, elapsed


def verify(original, candidate):
    index, after, expected, _ = original
    choice, other, actual, _ = candidate
    require(len(expected) == len(actual) <= 1, "V7 call count mismatch")
    for (x, y, _), (row, pred, _) in zip(expected, actual, strict=True):
        require(x == row and bits((y,)) == bits((pred,)), "V7 raw score mismatch")
    require(index == choice and after == other, "V7 action or successor mismatch")


def compare(case, model, factory, deadline, *, reverse=False):
    require(case in CASES, "unknown V7 case")
    start = perf_counter_ns()
    forest = factory(len(initiative.FEATURES), model["bias"], model["trees"])
    setup = perf_counter_ns() - start

    def candidate(values):
        (value,) = forest.predict([values])
        return value

    original = initiative.predict
    paths = {"original": lambda x: original(model, x), "candidate": candidate}
    steps, calls = ({k: [] for k in paths} for _ in range(2))
    games = []
    for offset in range(COUNT):
        seed, level = FIRST + offset, 2 + offset
        state = deal(seed, level)
        # Once can override at most once per team. Never share state across paths.
        teams = {k: (_actor(case, model), _actor(case, model)) for k in paths}
        trace = sha256()
        count = hits = 0
        while state.turn is not None:
            require(perf_counter_ns() < deadline, "V7 time budget exceeded")
            results = {}
            for name in reversed(paths) if (offset % 2) ^ reverse else paths:
                result = _step(state, teams[name], model, paths[name])
                steps[name].append(result[3])
                calls[name].extend(t for _, _, t in result[2])
                results[name] = result
            verify(results["original"], results["candidate"])
            action, state, rows, _ = results["original"]
            trace.update(bits((action, len(rows))))
            for x, y, _ in rows:
                trace.update(bits((*x, y)))
            hits += len(rows)
            count += 1
        games.append(
            {
                "seed": seed,
                "level": level,
                "steps": count,
                "calls": hits,
                "trace_sha256": trace.hexdigest(),
                "order": state.order,
                "scores": state.scores,
            }
        )
    return {
        "id": "guandan/v7/" + case,
        "games": games,
        "reversed": reverse,
        "setup_ns": setup,
        "steps": {k: timing(v) for k, v in steps.items()},
        "predictions": {k: timing(v) if v else None for k, v in calls.items()},
        "native_calls": len(calls["candidate"]),
        "decision": "retain_original",
    }


def run(library, path):
    from chalkstub.forest import NativeForest

    def factory(*args):
        return NativeForest(library, *args)

    start = perf_counter_ns()
    library_id = sha256(library.read_bytes()).hexdigest()
    model = load(path)
    trials = [compare(case, model, factory, start + BUDGET_NS) for case in CASES]
    repeat = [compare(case, model, factory, start + BUDGET_NS, reverse=True) for case in CASES]
    require(
        all(a["games"] == b["games"] for a, b in zip(trials, repeat, strict=True)),
        "V7 order-dependent result",
    )
    require(sha256(library.read_bytes()).hexdigest() == library_id, "library changed")
    require(load(path) == model, "model changed")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "V7 time budget exceeded")
    return {
        "schema": "playlemma.initiative/v1",
        "scope": "V7 tree score only, both teams same policy, diagnostic timing only",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "library_sha256": library_id,
        "model_sha256": PIN,
        "trials": trials,
        "repeat": repeat,
        "elapsed_ns": elapsed,
        "equivalence": "pass",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / MODEL)
    args = parser.parse_args()
    print(json.dumps(run(args.library, args.model), allow_nan=False, sort_keys=True))
