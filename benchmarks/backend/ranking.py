"""Measure the cost of moving only the integer final choice across the backend boundary."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from adapters import doudizhu, guandan
from benchmarks.backend.doudizhu import require, timing
from engines.doudizhu import player
from engines.guandan import policy

# Leave search and heuristic scoring in their original engines.
TRIALS = (
    ("guandan", "standard"),
    ("guandan", "fast"),
    ("doudizhu", "fast"),
    ("doudizhu", "v2"),
    ("doudizhu", "v2-pass"),
)


def evaluate(name, profile, state):
    if name == "guandan":
        view = state.observe()
        if len(view.moves) == 1:
            return None
        return [s.value for s in policy._evaluate(view, profile == "standard", "net", False)]
    view = state.actor()
    if len(view.actions) == 1:
        return None
    return [
        r[0]
        for r in player.evaluate(view, advanced=profile != "fast", always_yield=profile == "v2-pass")
    ]


def select(cpu, values):
    actions = [str(i) for i in range(len(values))]
    result = cpu.solve(actions, [1], [[value] for value in values])
    require(result.denominator == 1 and result.numerators == tuple(values), "changed scores")
    require(
        result.index == values.index(max(values)) and result.action == actions[result.index],
        "wrong first maximum",
    )
    return result.index


def compare(cpu, name, profile, *, first=92004001, count=8):
    require((name, profile) in TRIALS, "unsupported profile")
    api = guandan if name == "guandan" else doudizhu
    samples = {"original": [], "candidate": []}
    hits = scores = 0
    for i in range(count):
        state = api.new_game(first + i)
        order = ("original", "candidate") if i % 2 else ("candidate", "original")
        while api.turn(state) is not None:
            results = []
            for mode in order:
                begin = perf_counter_ns()
                if mode == "original":
                    index = (
                        player.choose(state.actor(), profile)
                        if profile in ("v2", "v2-pass")
                        else api.choose(state, profile)
                    )
                else:
                    values = evaluate(name, profile, state)
                    index = 0 if values is None else select(cpu, values)
                    if values is not None:
                        hits += 1
                        scores += len(values)
                after = api.play(state, index)
                samples[mode].append(perf_counter_ns() - begin)
                results.append((index, after))
            require(results[0] == results[1], f"decision mismatch at {name}/{profile}/{first + i}")
            state = results[0][1]
    require(hits > 0, "forced moves alone cannot prove replacement")
    times = {k: timing(v) for k, v in samples.items()}
    return {
        "game": name,
        "profile": profile,
        "first_seed": first,
        "deals": count,
        "steps": len(samples["original"]),
        "native_calls": hits,
        "scores": scores,
        "total_ratio": times["candidate"]["total_ns"] / times["original"]["total_ns"],
        "timing": times,
        "decision": "retain_original",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--uniform", action="store_true")
    args = parser.parse_args()
    from chalkstub.cpu import NativeCPU

    backend = NativeCPU(args.library)
    if args.uniform:
        from benchmarks.backend.uniform import Uniform

        backend = Uniform(backend)
    print(
        json.dumps(
            {
                "schema": "playlemma.integer-choice/v1",
                "uniform": args.uniform,
                "scope": "one world, choice only",
                "library_sha256": sha256(args.library.read_bytes()).hexdigest(),
                "trials": [compare(backend, *item) for item in TRIALS],
                "equivalence": "pass",
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
