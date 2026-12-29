"""Offline GD108 V4 differential. Only a trusted, explicitly supplied CPU library runs D0."""

import argparse
import json
import math
import platform
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

from engines.guandan import policy, structure
from projects.guandan.game import RULES, State, deal

# Follow the same V2 trajectory as projects/guandan/test_frontier.py::position.
DEALS = ((84400001, 2), (84570002, 3), (84570117, 14))
MODEL_SHA256 = "e228ca4681b75259c457662b13c3ce2bb2dd80c3ce2ee8cb1c7fefd436997e5e"
REPEATS = 6


def _sample_turn(obs, goal):
    # V4 has no reducer hook. Mirror only eligibility, then check coverage against
    # the real compare() on every turn with a choice.
    if (
        goal not in structure.OBJECTIVES
        or (goal == "win" and obs.order)
        or len(obs.moves) <= 1
        or obs.tribute
        or obs.resisted
        or len(obs.order) >= 2
        or not 2 <= len(obs.hand) <= 9
        or sum(obs.counts) > 24
        or any(len(m.cards) == len(obs.hand) for m in obs.moves)
    ):
        return False
    if structure.solve(obs) or structure.security(obs):
        return False
    if goal == "win" or obs.order == (obs.seat ^ 2,):
        return not structure.guaranteed(obs)
    return True


def decide(obs, goal="net", cpu=None):
    """Return the legal move index and, only on a D0 hit, its full V4 comparison."""
    if cpu is None or not _sample_turn(obs, goal):
        return structure.choose(obs, goal), None

    subset = structure._shortlist(obs, goal)  # Includes the original V3 inference.
    worlds = structure.WORLDS
    if not 1 <= len(subset) <= 3 or worlds != 10:
        raise ValueError("unexpected V4 sampling budget")
    rows = [[] for _ in subset]
    for state in structure._worlds(obs, worlds):
        for i, move in enumerate(subset):
            rows[i].append(structure._finish(state.play(move), obs.seat, goal))

    actions = tuple(map(str, subset))
    result = cpu.solve(actions, (1,) * worlds, rows)
    scores = result.numerators
    if result.denominator != worlds or len(scores) != len(subset):
        raise ValueError("incomplete D0 result")
    high = max(scores)
    first = scores.index(high)
    if result.index != first or result.action != actions[first]:
        raise ValueError("incorrect D0 winner or tie break")
    best = tuple(move for move, score in zip(subset, scores) if score == high)
    means = {move: score / worlds for move, score in zip(subset, scores)}
    comparison = structure.Comparison(
        best,
        means,
        "sample",
        f"按余牌数随机分配未见牌，共用 {worlds} 组样本，后续各座由 V1 续打。"
        "未按历史出牌意图修正分布，样本均值仅作参考。",
    )
    return subset[result.index], comparison


class _Step(NamedTuple):
    elapsed_ns: int
    action: int
    comparison: structure.Comparison | None
    after: State


def _step(state, goal, cpu):
    start = perf_counter_ns()
    obs = state.observe()
    action, comparison = decide(obs, goal, cpu)
    after = state.play(action)  # Validates against the original legal action list.
    return _Step(perf_counter_ns() - start, action, comparison, after)


def _check(step, expected, original, where):
    _, action, comparison, after = step
    if comparison != expected or (expected and tuple(comparison.values) != tuple(expected.values)):
        raise ValueError(f"sample coverage, scores, order or ties changed at {where}")
    if action != original.action or after != original.after:
        raise ValueError(f"action or next state changed at {where}")


def _fixtures(cpu):
    """Verify every turn and freeze only real sample hits for repeated timing."""
    modes = Counter()
    cases, records = [], []
    for seed, level in DEALS:
        state = deal(seed, level)
        while state.turn is not None:
            obs = state.observe()
            for goal in ("net", "win"):
                where = f"{seed}/{len(obs.history) + 1}/{goal}"
                comp = structure.compare(obs, goal) if len(obs.moves) > 1 else None
                mode = comp.mode if comp else "forced" if len(obs.moves) == 1 else "fallback"
                modes[mode] += 1
                original = _step(state, goal, None)
                expected = comp if mode == "sample" and cpu is not None else None
                _check(_step(state, goal, cpu), expected, original, where)
                if mode == "sample":
                    cases.append((state, goal, comp, original, where))
                    records.append(
                        {
                            "case": where,
                            "legal": len(obs.moves),
                            "values": list(comp.values.items()),
                            "best": comp.best,
                            "action": original.action,
                        }
                    )
            # Neither the hidden allocation nor a seed enters the decision adapter.
            state = state.play(policy.choose(obs))
    if not cases:
        raise ValueError("no V4 sample coverage")
    return cases, records, modes


def _timing(passes):
    samples = sorted(x for batch in passes for x in batch)
    return {
        "total_ns": sum(samples),
        "pass_ns": [sum(batch) for batch in passes],
        **{f"p{p}_ns": samples[math.ceil(p * len(samples) / 100) - 1] for p in (50, 95, 99)},
        "samples_ns": passes,
    }


class _MeasuredCPU:
    """Time the public binding, including request packing and result decoding."""

    def __init__(self, cpu):
        self.cpu = cpu
        self.times = []

    def solve(self, actions, weights, rows):
        start = perf_counter_ns()
        result = self.cpu.solve(actions, weights, rows)
        self.times.append(perf_counter_ns() - start)
        return result


def replay(cpu):
    cases, records, modes = _fixtures(cpu)
    times = {"original": [], "candidate": []}
    calls = []
    # Alternate complete passes so the second path does not always inherit hot caches.
    for n in range(REPEATS):
        for name in reversed(times) if n % 2 else times:
            engine = _MeasuredCPU(cpu) if name == "candidate" and cpu is not None else None
            elapsed = []
            for state, goal, comp, original, where in cases:
                step = _step(state, goal, engine)
                _check(step, comp if engine is not None else None, original, where)
                elapsed.append(step.elapsed_ns)
            times[name].append(elapsed)
            if engine is not None:
                if len(engine.times) != len(cases):
                    raise ValueError("incomplete D0 coverage")
                calls.append(engine.times)

    timing = {key: _timing(value) for key, value in times.items()}
    ratio = timing["candidate"]["total_ns"] / timing["original"]["total_ns"]
    return {
        "rules": RULES,
        "deals": DEALS,
        "modes": modes,
        "verified_decisions": sum(modes.values()),
        "worlds": structure.WORLDS,
        "sample_cases": records,
        "tied_cases": sum(len(r["best"]) > 1 for r in records),
        "shapes": Counter(f"{len(r['values'])}x{structure.WORLDS}" for r in records),
        "repeats": REPEATS,
        "timed_decisions_per_path": len(cases) * REPEATS,
        "timed_d0_calls": sum(map(len, calls)),
        "d0_binding": _timing(calls) if calls else None,
        "action_values": sum(len(r["values"]) for r in records),
        "equivalence": "pass",
        "timing": timing,
        "candidate_over_original": ratio,
        "verdict": "control" if cpu is None else "hold" if ratio > 1 else "diagnostic",
        "slower": ratio > 1 if cpu is not None else None,
        "scope": "Warm sample turns only: observe, V4 gates, V3 shortlist, paired V1 rollouts, "
        "aggregation (including D0 packing and decoding), ties, choice and play. "
        "Excludes fixture generation, model/library load and independent checks. "
        "Three V2 trajectories, both goals. No strength or production speed claim.",
    }


def evaluate(library, uniform=False):
    model = Path(structure.__file__).with_name("v3.json")
    if sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("unexpected V3 model")
    cpu = None
    if library is not None:
        from chalkstub.cpu import NativeCPU

        cpu = NativeCPU(library)
        if uniform:
            from benchmarks.backend.uniform import Uniform

            cpu = Uniform(cpu)
    result = replay(cpu)
    result.update(
        schema="playlemma.gd108-backend/v1",
        python=platform.python_version(),
        machine=platform.machine(),
        model_sha256=MODEL_SHA256,
        structure_sha256=sha256(Path(structure.__file__).read_bytes()).hexdigest(),
        backend="chalkstub" if cpu is not None else "python-control",
        library_sha256=sha256(library.read_bytes()).hexdigest() if cpu is not None else None,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path, help="trusted local Chalkstub CPU library")
    mode.add_argument("--control", action="store_true", help="run original V4 on both sides")
    parser.add_argument("--uniform", action="store_true", help="reuse fixed-weight layouts")
    args = parser.parse_args()
    if args.uniform and not args.library:
        parser.error("--uniform requires --library")
    try:
        report = evaluate(args.library, args.uniform)
        report["uniform"] = args.uniform
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        ArithmeticError,
        AttributeError,
    ) as exc:
        # Loader errors can contain private paths. Never count fallback as a D0 hit.
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(json.dumps({"verdict": "error", "error": message}))
        return 2
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return int(report["verdict"] == "hold")


if __name__ == "__main__":
    raise SystemExit(main())
