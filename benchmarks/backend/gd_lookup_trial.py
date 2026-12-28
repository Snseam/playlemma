"""Cold-process GD108 V8 Actors and single V9 Students. Trusted local builds only."""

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
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock
from unittest.mock import patch

from benchmarks.backend import gd_policy as gp
from benchmarks.backend.danzero_trial import LIMIT, digest, peak, positive, verify_times
from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.gd_lookup import LookupAdapter

CASES = gp.CASES[:3] + gp.CASES[7:10]
FIRST = (92029001, 92030001)
DEALS = 13
SIDES = ("original", "tuple", "lookup")
TIMEOUT = 240
FROZEN = "36d5d4ca8738f0f2050223e691ce939434ab1d1564415cd08f25425cd08cf5ab"
ASSETS = "c4aee59fb1c1d627d179d3fa655621cae7af438c8ee7dcab8bd86535442a0baf"
SOURCES = (
    "gd_moves.cpp",
    "gd_rows.cpp",
    "gd_rows.py",
    "gd_policy.py",
    "gd_lookup.cpp",
    "gd_lookup.py",
    "gd_lookup_trial.py",
)


def fingerprint(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sources():
    return {name: gp.digest(Path(__file__).with_name(name)) for name in SOURCES}


def plan(attempt):
    require(type(attempt) is int and attempt in (1, 2), "attempt")
    keys = CASES if attempt == 1 else CASES[::-1]
    first, second = FIRST if attempt == 1 else FIRST[::-1]
    return [
        (key, start, side)
        for key in keys
        for start, order in ((first, SIDES), (second, SIDES[::-1]))
        for side in order
    ]


def review(row, assets, pins, library):
    # Compare the real policy calls including forced moves and the unmodified
    # native shortlist, not just the chosen Move or the score at settlement.
    players = [gp._player(row, assets, pins) for _ in SIDES]
    adapters = [LookupAdapter(library, restore=r) for r in (True, False)]
    games = []
    for first in FIRST:
        for i in range(DEALS):
            state = gp.deal(first + i, i + 2)
            moves, rank, trace = sha256(), sha256(), sha256()
            steps = choices = count = returned = 0
            while state.turn is not None:
                require(steps < 440, "move limit")
                obs = state.observe()
                n = len(obs.moves)
                control = gp.step(state, (players[0],) * 2, row["config"])
                for player, adapter in zip(players[1:], adapters, strict=True):
                    with adapter.active():
                        alt = state.observe()
                        require(replace(alt, moves=tuple(alt.moves)) == obs, "legal moves")
                        check = gp.step(state, (player,) * 2, row["config"])
                        gp.verify(control, check)
                if n > 1:
                    choices += 1
                    returned += len(control.evidence[0][-1]) // 8
                count += n
                moves.update(repr(obs.moves).encode())
                rank.update(repr(control.evidence).encode())
                trace.update(repr((n, control.action, control.after)).encode())
                state = control.after
                steps += 1
            games.append(
                {
                    "seed": first + i,
                    "level": i + 2,
                    "steps": steps,
                    "lookups": choices,
                    "rows": count,
                    "returned": returned,
                    "order": list(state.order),
                    "scores": list(state.scores),
                    "moves_sha256": moves.hexdigest(),
                    "rank_sha256": rank.hexdigest(),
                    "trace_sha256": trace.hexdigest(),
                }
            )
    for adapter in adapters:
        require(
            adapter.move_calls == sum(g["steps"] for g in games)
            and adapter.lookups == (0 if adapter.restore else sum(g["lookups"] for g in games))
            and not adapter.fallbacks,
            "audit coverage",
        )
    return games


def measure(player, first):
    samples, traces = [], []
    for i in range(DEALS):
        state = gp.deal(first + i, 2 + i)
        trace = sha256()
        steps = 0
        while state.turn is not None:
            require(steps < 440, "move limit")
            start = clock()
            obs = state.observe()
            index = player(obs)
            state = state.play(index)
            samples.append(clock() - start)
            trace.update(repr((len(obs.moves), index, state)).encode())
            steps += 1
        traces.append(trace.hexdigest())
    return {"traces": traces, "timing": timing(samples)}


def cache_at(stack, directory):
    from research.guandan.v8 import native
    from research.guandan.v9 import build

    for module in (native, build):
        module.library.cache_clear()
        stack.callback(module.library.cache_clear)
        stack.enter_context(patch.object(module, "CACHE", directory))
    return native, build


def worker(assets, library, cache, side, key, first):
    start = clock()
    import numpy as np

    from benchmarks.guandan.v9 import dev  # noqa: F401
    from research.guandan.v8 import search  # noqa: F401
    from research.guandan.v9 import ensemble  # noqa: F401

    with ExitStack() as stack:
        cache_at(stack, cache)
        init = clock()
        rows, pins = gp.validate(assets)
        require(fingerprint(pins) == ASSETS, "asset drift")
        by_name = {row["id"]: row for row in rows}
        pin = None if side == "original" else gp.digest(library)
        if side == "audit":
            data = {
                "cases": {k: review(by_name[k], assets, pins, library) for k in CASES},
                "sources": sources(),
            }
        else:
            player = gp._player(by_name[key], assets, pins)
            adapter = None
            if side != "original":
                adapter = LookupAdapter(library, restore=side == "tuple")
                stack.enter_context(adapter.active())
            setup = clock() - init
            data = dict(id=key, first=first, setup_ns=setup, **measure(player, first))
            data.update(
                move_calls=adapter.move_calls if adapter else 0,
                lookups=adapter.lookups if adapter else 0,
                fallbacks=adapter.fallbacks if adapter else 0,
            )
        if pin:
            require(gp.digest(library) == pin, "library drift")
    return dict(
        side=side,
        assets_sha256=ASSETS,
        library_sha256=pin,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        peak_rss_bytes=peak(),
        elapsed_ns=clock() - start,
        **data,
    )


def verify_worker(row, side, pin):
    common = {
        "side",
        "assets_sha256",
        "library_sha256",
        "machine",
        "python",
        "numpy",
        "peak_rss_bytes",
        "elapsed_ns",
    }
    extra = (
        {"cases", "sources"}
        if side == "audit"
        else {
            "id",
            "first",
            "setup_ns",
            "timing",
            "traces",
            "move_calls",
            "lookups",
            "fallbacks",
        }
    )
    require(
        set(row) == common | extra
        and row["side"] == side
        and row["assets_sha256"] == ASSETS
        and digest(pin)
        and row["library_sha256"] == (None if side == "original" else pin)
        and (row["machine"], row["python"], row["numpy"]) == ("arm64", "3.12.11", "2.3.0")
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= LIMIT
        and positive(row["elapsed_ns"]),
        "worker identity or budget",
    )


def verify_review(audit):
    verify_worker(audit, "audit", audit["library_sha256"])
    require(
        audit["sources"] == sources() and fingerprint(audit["cases"]) == FROZEN,
        "source or control drift",
    )


def summarize(attempt, audit, trials, wall_ns):
    verify_review(audit)
    elapsed = audit["elapsed_ns"]
    costs = {}
    pin = audit["library_sha256"]
    for (key, first, side), row in zip(plan(attempt), trials, strict=True):
        verify_worker(row, side, pin)
        offset = FIRST.index(first) * DEALS
        games = audit["cases"][key][offset : offset + DEALS]
        steps = sum(g["steps"] for g in games)
        calls = sum(g["lookups"] for g in games)
        require(
            row["id"] == key
            and positive(row["first"])
            and row["first"] == first
            and row["traces"] == [g["trace_sha256"] for g in games],
            "wrong trial or trace",
        )
        counts = row["move_calls"], row["lookups"], row["fallbacks"]
        require(
            all(type(x) is int for x in counts)
            and calls > 0
            and counts
            == (steps if side != "original" else 0, calls if side == "lookup" else 0, 0),
            "missing execution or fallback",
        )
        t = row["timing"]
        verify_times(t, steps)
        require(
            positive(row["setup_ns"])
            and all(positive(v) for k, v in t.items() if k != "samples_ns"),
            "timing type",
        )
        total = row["setup_ns"] + t["total_ns"]
        require(total <= row["elapsed_ns"], "wall time")
        elapsed += row["elapsed_ns"]
        costs[key, first, side] = total, t["p99_ns"]
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "budget")

    def passes(key, first):
        (b, p), (full, _), (c, q) = (costs[key, first, side] for side in SIDES)
        return 10 * c <= 9 * b and 10 * q <= 11 * p and c < full

    return {
        "schema": "playlemma.gd-lookup/v1",
        "attempt": attempt,
        "verdict": "pass",
        "library_sha256": pin,
        "audit": audit,
        "trials": trials,
        "wall_ns": wall_ns,
        "decisions": {
            k: "local_trial" if all(passes(k, i) for i in FIRST) else "retain_original"
            for k in CASES
        },
    }


def joint(reports):
    for attempt, r in zip((1, 2), reports, strict=True):
        require(
            positive(r["attempt"])
            and r == summarize(attempt, r["audit"], r["trials"], r["wall_ns"]),
            "lookup report",
        )
    require(reports[0]["library_sha256"] == reports[1]["library_sha256"], "lookup library")
    return {
        k: "local_trial"
        if all(r["decisions"][k] == "local_trial" for r in reports)
        else "retain_original"
        for k in CASES
    }


def run(assets, library, attempt):
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        cache = Path(tmp)
        native, build = cache_at(stack, cache)
        rows, pins = gp.validate(assets)
        require(fingerprint(pins) == ASSETS, "asset drift")
        native.library()
        build.library("student")
        built = {path: gp.digest(path) for path in cache.glob("*.so")}
        require(len(built) == 2, "actor and student builds")
        start = clock()

        def process(key, first, side):
            remaining = TIMEOUT - (clock() - start) / 1e9
            require(remaining > 0, "deadline")
            cmd = [
                sys.executable,
                "-Bs",
                "-m",
                "benchmarks.backend.gd_lookup_trial",
                "--assets",
                str(assets),
                "--library",
                str(library),
                "--cache",
                tmp,
                "--worker",
                side,
                "--key",
                key,
                "--first",
                str(first),
            ]
            return json.loads(
                subprocess.check_output(cmd, timeout=remaining, stderr=subprocess.PIPE)
            )

        audit = process(CASES[0], FIRST[0], "audit")
        verify_review(audit)
        trials = [process(*item) for item in plan(attempt)]
        require(gp.validate(assets) == (rows, pins), "input drift")
        require(
            {path: gp.digest(path) for path in cache.glob("*.so")} == built,
            "policy library drift",
        )
        return summarize(attempt, audit, trials, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--attempt", type=int, choices=(1, 2))
    action.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--key", choices=CASES)
    parser.add_argument("--first", type=int, choices=FIRST)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if any(bool(x) != bool(args.worker) for x in (args.key, args.first, args.cache)):
        parser.error("only workers use key, first and cache")
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        root = args.assets.resolve(strict=True)
        paths = [*sys.path, args.library]
        if args.cache:
            paths.append(args.cache)
        require(not any(Path(p).resolve().is_relative_to(root) for p in paths), "data only")
        result = (
            worker(root, args.library, args.cache, args.worker, args.key, args.first)
            if args.worker
            else run(root, args.library, args.attempt)
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - no private paths in failures
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
