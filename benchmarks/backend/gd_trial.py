"""Three cold-process GD108 DanZero paths. Only local, explicitly trusted artifacts."""

import argparse
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from benchmarks.backend import danzero as dz
from benchmarks.backend.danzero_trial import (
    LIMIT,
    PIN,
    TIMEOUT,
    digest,
    peak,
    positive,
    verify_times,
)
from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.gd_rows import Adapter

SCHEMA = "playlemma.gd-rows/v1"
FIRST = (92025001, 92026001)
DEALS = 16
SIDES = ("original", "moves", "rows")
SOURCES = ("gd_moves.cpp", "gd_rows.cpp", "gd_rows.py", "gd_trial.py")
# Unmodified 586c1e2, before either candidate ran on these deals.
FROZEN = "4e1dea4c01ef6b172314b11222c65c64af8995386cf97833e0cb563115ce4777"


def plan(attempt):
    require(type(attempt) is int and attempt in (1, 2), "unknown attempt")
    first, second = FIRST[:: 1 if attempt == 1 else -1]
    return ((first, SIDES), (second, SIDES[::-1]))


def sources():
    return {k: sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in SOURCES}


def review(model, adapter):
    """Compare declared actions, every feature (also forced), actual Q bits and successors."""
    original = dz.Player(model, False)
    candidate = dz.Player(model, False)
    games = []
    for first in FIRST:
        for i in range(DEALS):
            seed, level = first + i, 2 + i % 13
            state = dz.deal(seed, level)
            trace, moves, features, scores = sha256(), sha256(), sha256(), sha256()
            sizes = []
            while state.turn is not None:
                require(len(sizes) < 440, "move limit")
                obs = state.observe()
                n = len(obs.moves)
                x = model.features(obs)
                expected = original.step(state)
                raw, proposal, index, after = expected
                require(proposal == index == model(obs) and after == state.play(index), "control")
                sizes.append(n)
                trace.update(repr((n, index, after)).encode())
                moves.update(repr(obs.moves).encode())
                features.update(x.tobytes())
                if raw is not None:
                    scores.update(raw)
                for rows in (False, True):
                    with adapter.install(candidate.actor, write_rows=rows):
                        alt = state.observe()
                        require(replace(alt, moves=tuple(alt.moves)) == obs, "declaration mismatch")
                        y = candidate.actor.features(alt)
                        require(
                            y.dtype.str == x.dtype.str == "<f4"
                            and y.shape == x.shape == (n, 567)
                            and y.tobytes() == x.tobytes(),
                            "feature mismatch",
                        )
                        require(
                            candidate.step(state) == expected, "Q, action or successor mismatch"
                        )
                        require(not adapter.fallbacks, "fallback during review")
                state = after
            games.append(
                {
                    "seed": seed,
                    "level": level,
                    "sizes": sizes,
                    "order": list(state.order),
                    "scores": list(state.scores),
                    "trace_sha256": trace.hexdigest(),
                    "moves_sha256": moves.hexdigest(),
                    "features_sha256": features.hexdigest(),
                    "q_sha256": scores.hexdigest(),
                }
            )
    sizes = [n for game in games for n in game["sizes"]]
    require(
        adapter.move_calls == len(sizes)
        and adapter.row_calls == len(sizes) + sum(n > 1 for n in sizes),
        "incomplete native review",
    )
    return games


def measure(model, adapter, first):
    traces, samples = [], []
    for i in range(DEALS):
        state = dz.deal(first + i, 2 + i % 13)
        trace = sha256()
        steps = 0
        while state.turn is not None:
            require(steps < 440, "move limit")
            start = clock()
            obs = state.observe()
            index = model(obs)
            state = state.play(index)
            samples.append(clock() - start)
            trace.update(repr((len(obs.moves), index, state)).encode())
            steps += 1
        traces.append(trace.hexdigest())
    return {
        "first": first,
        "traces": traces,
        "timing": timing(samples),
        "move_calls": adapter.move_calls if adapter else 0,
        "row_calls": adapter.row_calls if adapter else 0,
        "fallbacks": adapter.fallbacks if adapter else 0,
    }


def worker(assets, library, side, first):
    start = clock()
    root = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path)
        and not library.resolve(strict=True).is_relative_to(root),
        "asset tree must remain data only",
    )
    import numpy as np

    with ExitStack() as stack:
        init = clock()
        model, hashes = dz.load(assets)
        pin = adapter = None
        if side != "original":
            pin = sha256(library.read_bytes()).hexdigest()
            adapter = Adapter(library)
            require(adapter.rows is not None, "native adapter unavailable")
            if side != "audit":
                stack.enter_context(adapter.install(model, write_rows=side == "rows"))
        setup = clock() - init
        if side == "audit":
            data = {"games": review(model, adapter), "sources": sources()}
        else:
            data = dict(setup_ns=setup, **measure(model, adapter, first))
        if adapter:
            require(pin == sha256(library.read_bytes()).hexdigest(), "library drift")
    return dict(
        side=side,
        model_sha256=hashes[dz.ASSET],
        library_sha256=pin,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        peak_rss_bytes=peak(),
        elapsed_ns=clock() - start,
        **data,
    )


def verify_worker(row, side, pin):
    fields = {
        "side",
        "python",
        "numpy",
        "machine",
        "model_sha256",
        "library_sha256",
        "peak_rss_bytes",
        "elapsed_ns",
    }
    extra = (
        {"games", "sources"}
        if side == "audit"
        else {"first", "traces", "timing", "setup_ns", "move_calls", "row_calls", "fallbacks"}
    )
    require(
        set(row) == fields | extra
        and row["side"] == side
        and (row["python"], row["numpy"], row["machine"]) == ("3.12.11", "2.3.0", "arm64")
        and row["model_sha256"] == PIN
        and digest(pin)
        and row["library_sha256"] == (None if side == "original" else pin)
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= LIMIT
        and positive(row["elapsed_ns"])
        and row["elapsed_ns"] <= TIMEOUT * 10**9,
        "worker identity or limit",
    )


def verify_review(audit):
    verify_worker(audit, "audit", audit["library_sha256"])
    require(audit["sources"] == sources(), "source mismatch")
    raw = json.dumps(audit["games"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == FROZEN, "control game mismatch")


def evaluate(costs):
    (base, tail), (moves, mt), (rows, rt) = (costs[k] for k in SIDES)
    return {
        "moves": 10 * moves <= 9 * base and 10 * mt <= 11 * tail,
        "rows": 10 * rows <= 9 * base
        and 10 * rt <= 11 * tail
        and rows < moves
        and 10 * rt <= 11 * mt,
    }


def summarize(attempt, audit, blocks, wall_ns):
    verify_review(audit)
    elapsed = audit["elapsed_ns"]
    gates = []
    for (first, sides), block in zip(plan(attempt), blocks, strict=True):
        offset = FIRST.index(first) * DEALS
        games = audit["games"][offset : offset + DEALS]
        sizes = [n for g in games for n in g["sizes"]]
        costs = {}
        for side, row in zip(sides, block, strict=True):
            verify_worker(row, side, audit["library_sha256"])
            require(
                positive(row["first"])
                and row["first"] == first
                and row["traces"] == [g["trace_sha256"] for g in games],
                "unexpected trial or successor",
            )
            counts = (row["move_calls"], row["row_calls"], row["fallbacks"])
            require(
                all(type(x) is int for x in counts)
                and counts
                == (
                    0 if side == "original" else len(sizes),
                    sum(n > 1 for n in sizes) if side == "rows" else 0,
                    0,
                ),
                "candidate skipped, retried or fell back",
            )
            stats = row["timing"]
            verify_times(stats, len(sizes))
            require(all(positive(v) for k, v in stats.items() if k != "samples_ns"), "timing")
            total = row["setup_ns"] + stats["total_ns"]
            require(positive(row["setup_ns"]) and total <= row["elapsed_ns"], "setup")
            costs[side] = (total, stats["p99_ns"])
            elapsed += row["elapsed_ns"]
        gates.append(evaluate(costs))
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "total budget")
    decisions = {
        k: "local_trial" if all(g[k] for g in gates) else "retain_original" for k in SIDES[1:]
    }
    return {
        "schema": SCHEMA,
        "id": dz.CASES[0],
        "attempt": attempt,
        "verdict": "pass",
        "wall_ns": wall_ns,
        "audit": audit,
        "blocks": blocks,
        "decisions": decisions,
    }


def joint(reports):
    for attempt, report in zip((1, 2), reports, strict=True):
        require(
            report == summarize(attempt, report["audit"], report["blocks"], report["wall_ns"])
            and positive(report["attempt"]),
            "invalid report",
        )
    require(
        reports[0]["audit"]["library_sha256"] == reports[1]["audit"]["library_sha256"],
        "different libraries",
    )
    return {
        k: "local_trial"
        if all(r["decisions"][k] == "local_trial" for r in reports)
        else "retain_original"
        for k in SIDES[1:]
    }


def run(assets, library, attempt):
    order = plan(attempt)
    start = clock()

    def process(side, first):
        cmd = [
            sys.executable,
            "-B",
            "-s",
            "-m",
            "benchmarks.backend.gd_trial",
            "--assets",
            str(assets),
            "--library",
            str(library),
            "--worker",
            side,
            "--first",
            str(first),
        ]
        remaining = TIMEOUT - (clock() - start) / 1e9
        require(remaining > 0, "shared trial deadline")
        return json.loads(subprocess.check_output(cmd, timeout=remaining, stderr=subprocess.PIPE))

    audit = process("audit", FIRST[0])
    verify_review(audit)
    blocks = [[process(side, first) for side in sides] for first, sides in order]
    return summarize(attempt, audit, blocks, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    parser.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--first", type=int, choices=FIRST)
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
        output = (
            worker(args.assets, args.library, args.worker, args.first)
            if args.worker
            else run(args.assets, args.library, args.attempt)
        )
        print(json.dumps(output, sort_keys=True, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - keep local artifact paths out of public logs
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
