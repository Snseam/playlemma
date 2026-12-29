"""Offline PP45 opening replay. Run make build first. No service hooks."""

import argparse
import json
import math
import platform
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from pp45.engine import deal
from pp45.player import View

from engines.pp45 import objectives

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "projects/pp45"
OPENINGS = ROOT / "engines/pp45/results.json"
SEEDS = range(890100001, 890100017)
REPEATS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _rows(ids, raw, worlds, cpu):
    if cpu is None:
        # Same floating operations and order as objectives._estimated.
        weights = [1.0] * worlds
        mass = sum(weights)
        rows = []
        for i, (points, signs) in zip(ids, raw):
            net = sum(w * x for w, x in zip(weights, points)) / mass
            win = sum(w * (s + 1) / 2 for w, s in zip(weights, signs)) / mass
            rows.append((i, net, win))
        return rows

    names = [str(i) for i in ids]
    weights = [1] * worlds
    points, signs = zip(*raw)
    results = cpu.solve_batch([("net", names, weights, points), ("sign", names, weights, signs)])
    for result in results:
        if isinstance(result, Exception):
            raise result
        require(
            result.denominator == worlds and len(result.numerators) == len(ids),
            "wrong D0 denominator or candidate count",
        )
    net, sign = results
    # V12 returns int32 points and +/-1 signs. At 576 worlds both original
    # floating sums are exact. The D0 argmax cannot resolve PP45 tie breaks.
    return [
        (i, x / worlds, (s + worlds) / (2 * worlds))
        for i, x, s in zip(ids, net.numerators, sign.numerators)
    ]


def replay(view, reference, raw, cpu):
    """Use the original proposal order and metadata only. Keep all other reports intact."""
    if (
        view.history
        or view.opp_n != 15
        or reference.method != "v12-common-world-rollout"
        or not reference.worlds
    ):
        return reference
    ids = [a.index for a in reference.actions]
    require(
        len(raw) == len(ids) and all(len(p) == len(s) == reference.worlds for p, s in raw),
        "wrong rollout shape",
    )
    rows = _rows(ids, raw, reference.worlds, cpu)
    return objectives._report(
        view, reference.objective, rows, False, reference.method, reference.worlds, reference.note
    )


def _assets():
    from v12.deep import spec

    cfg = spec()["matches"][0]["first"]
    manifest = json.loads((ARCHIVE / "SHA256SUMS.json").read_bytes())
    paths = [
        cfg["root"],
        cfg["roller"],
        "compact_data/small-5.bin",
        "compact_data/v8-6.bin",
        "v11_data/selected/filter.npz",
    ]
    hashes = {p: sha256((ARCHIVE / p).read_bytes()).hexdigest() for p in paths}
    require(all(digest == manifest[p] for p, digest in hashes.items()), "PP45 weight mismatch")
    return hashes


def _trial(view, expected, hands, roller, params, cpu):
    ids = [a.index for a in expected.actions]
    start = perf_counter_ns()
    require(roller.lib.fast11_init(params, len(params)), "V12 init failed")
    raw = roller.evaluate(view, ids, hands)
    split = perf_counter_ns()
    report = replay(view, expected, raw, cpu)
    end = perf_counter_ns()
    require(report is not expected and report == expected, "report mismatch or unexpected bypass")
    return raw, {"reduction_ns": end - split, "continuation_and_reduction_ns": end - start}


def _summary(samples):
    summary = {}
    for phase in ("reduction_ns", "continuation_and_reduction_ns"):
        values = {}
        for side in ("original", "candidate"):
            times = sorted(sample[side][phase] for sample in samples)
            values[side] = {
                "total": sum(times),
                **{f"p{p}": times[math.ceil(len(times) * p / 100) - 1] for p in (50, 95, 99)},
            }
        ratio = values["candidate"]["total"] / values["original"]["total"]
        summary[phase] = dict(values, candidate_over_original=ratio, slower=ratio > 1)
    return summary


def _posterior_control(cpu):
    # A real follow-up whose win probabilities cannot come from unit weights.
    state = deal(SEEDS[0])
    view = View.from_state(state.play(state.actions()[0]))
    ref = objectives.solve(view, "net")
    require(
        ref.worlds and any(a.win != round(a.win * ref.worlds) / ref.worlds for a in ref.actions),
        "missing floating posterior control",
    )
    require(replay(view, ref, None, cpu) is ref, "posterior was replaced")
    return {"seed": SEEDS[0], "first_move": 0, "worlds": ref.worlds, "bypassed": True}


def evaluate(library, uniform=False):
    from gpu.sample_fast import sample_hands

    cpu = None
    if library is not None:
        from chalkstub.cpu import NativeCPU

        cpu = NativeCPU(library)
        if uniform:
            from benchmarks.backend.uniform import Uniform

            cpu = Uniform(cpu)
    hashes = _assets()
    cases = json.loads(OPENINGS.read_bytes())["opening_cases"]
    require([case["seed"] for case in cases] == list(SEEDS), "unexpected opening seeds")
    cfg, _, _, roller, params, _ = objectives._models()
    settings = cfg["alt"]["open"]
    require(settings["n"] == 576 and settings["power"] == 0, "expected equal-weight openings")
    trials = []
    for k, case in enumerate(cases):
        view = View.from_state(deal(case["seed"]))
        args = (view.hand, view.opp_n, view.history, view.seat, settings["n"])
        hands = sample_hands(*args)
        require(
            len(hands) == settings["n"] and hands == objectives.exact_hands(*args),
            "sample differs from public legal-history sampler",
        )
        for j, objective in enumerate(objectives.OBJECTIVES):
            expected = objectives.solve(view, objective)
            where = f"{case['seed']}/{objective}"
            require(
                expected.as_dict() == case["reports"][objective] and expected.worlds == len(hands),
                f"original differs from published report at {where}",
            )
            for repeat in range(REPEATS):
                order = ("original", "candidate")
                if (k + j + repeat) % 2:
                    order = order[::-1]
                sample = {
                    "seed": case["seed"],
                    "objective": objective,
                    "repeat": repeat,
                    "first": order[0],
                    "actions": len(expected.actions),
                    "choice": expected.choice,
                    "best_indices": expected.best_indices,
                }
                matrices = {}
                for side in order:
                    backend = cpu if side == "candidate" else None
                    raw, sample[side] = _trial(view, expected, hands, roller, params, backend)
                    matrices[side] = raw
                require(matrices["original"] == matrices["candidate"], f"rollout mismatch at {where}")
                trials.append(sample)

    posterior = _posterior_control(cpu)
    timing = _summary(trials)
    slower = any(row["slower"] for row in timing.values())
    unique = [t for t in trials if t["repeat"] == 0]
    return {
        "schema": "playlemma.pp45-backend/v1",
        "backend": "chalkstub" if cpu is not None else "python-control",
        "verdict": ("hold" if slower else "diagnostic") if cpu is not None else "control",
        "scope": "Warm V12 opening replays. Fixed proposals and common sampled hands. "
        "Reduction includes packing, both channels, decoding, utility and ties. "
        "Excludes proposal generation, sampling, cold start and differential checks.",
        "excluded": [
            "history and floating posterior",
            "exact-one-card",
            "forced",
            "network-fallback",
            "full-game strength and end-to-end speed",
        ],
        "python": platform.python_version(),
        "machine": platform.machine(),
        "model_sha256": hashes,
        "library_sha256": sha256(library.read_bytes()).hexdigest() if library is not None else None,
        "opening_archive_sha256": sha256(OPENINGS.read_bytes()).hexdigest(),
        "objectives_sha256": sha256(Path(objectives.__file__).read_bytes()).hexdigest(),
        "openings": len(cases),
        "worlds_per_opening": settings["n"],
        "reports": len(unique),
        "action_values": sum(t["actions"] for t in unique),
        "posterior_control": posterior,
        "repeats": REPEATS,
        "timed_reports_per_path": len(trials),
        "d0_requests": 2 * len(trials) if cpu is not None else 0,
        "timing": timing,
        "by_objective": {
            o: _summary([t for t in trials if t["objective"] == o]) for o in objectives.OBJECTIVES
        },
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path, help="explicit local D0 CPU library")
    mode.add_argument("--control", action="store_true", help="run both sides without Chalkstub")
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
        ArithmeticError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(json.dumps({"verdict": "error", "error": message}))
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return int(report["verdict"] == "hold")


if __name__ == "__main__":
    raise SystemExit(main())
