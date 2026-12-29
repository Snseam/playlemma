"""Isolated V7 shortlist replay. The audited and timed paths run in fresh processes."""

import argparse
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from benchmarks.backend import student
from benchmarks.backend.compact import digest
from benchmarks.backend.danzero_trial import LIMIT, peak, positive, verify_times
from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.gd_lookup_trial import fingerprint
from benchmarks.backend.inventory import inventory

BATCHES = {92016001: 4, 92033001: 8, 92034001: 8, 92035001: 8, 92036001: 8}
NEW = (92035001, 92036001)
SIDES = ("original", "candidate")
TIMEOUT = 240
HISTORY = "46e196e9b5a396e72f0ac82b1a7e105f11a0d5829c33faadda745c4172d3f3f8"


def play(actor, first, audit):
    from pp45.engine import deal
    from pp45.player import View

    trace, root, actions = sha256(), sha256(), sha256()
    steps = calls = scores = posterior = cells = 0
    samples = []
    history = []
    for seed in range(first, first + BATCHES[first]):
        state = deal(seed)
        game = sha256()
        for _ in range(61):
            probe = student.Probe(actor) if audit else None
            with probe.instrument() if audit else nullcontext():
                start = clock()
                view = View.from_state(state)
                i = actor.choose(view)
                require(type(i) is int and 0 <= i < len(view.actions), "illegal choice")
                move = view.actions[i]
                state = state.play(move)
                elapsed = clock() - start
            steps += 1
            actions.update(repr((seed, i, state)).encode())
            if audit:
                observed = probe.raw, probe.posterior, probe.scores
                trace.update(repr((seed, view, *observed, i, state)).encode())
                game.update(repr(((i, move, state), *observed)).encode())
                if probe.raw is not None:
                    hands, raw, rows = probe.raw
                    require(0 < len(hands) <= 128, "unexpected number of worlds")
                    require(len(rows) == min(8, len(view.actions)), "shortlist width")
                    require([k for k, _ in probe.scores] == [k for k, _ in rows], "selection order")
                    root.update(raw)
                    calls += 1
                    scores += probe.network_scores
                    cells += probe.raw_cells
                    posterior += probe.posterior is not None
            else:
                samples.append(elapsed)
            if state.winner is not None:
                require(sum(state.scores) == 0, "settlement")
                actions.update(repr(state.scores).encode())
                trace.update(repr(state.scores).encode())
                history.append(game.hexdigest())
                break
        else:
            raise ValueError("turn bound")
    if not audit:
        return {"action_sha256": actions.hexdigest(), "timing": timing(samples)}
    if first == student.FIRST:
        path = Path(__file__).with_name("results") / "student.json"
        require(digest(path) == HISTORY, "historical report")
        row = json.loads(path.read_bytes())["players"][2]
        require(history == [g["trace_sha256"] for g in row["games"]], "historical trace")
    require(0 < posterior <= calls and cells > 0, "empty replay")
    return {
        "reference": {
            "first": first,
            "deals": BATCHES[first],
            "steps": steps,
            "calls": calls,
            "scores": scores,
            "posterior": posterior,
            "rollout_cells": cells,
            "root_sha256": root.hexdigest(),
            "trace_sha256": trace.hexdigest(),
            "action_sha256": actions.hexdigest(),
        }
    }


FROZEN = "58af9e43ce47e65c12d716a8a823482ac25c01ce1c860924e1fa5546b00a7f59"
MODEL = "1e99cf0c42863e2fb495b272dec08e604a0d57938bed6522a5e96ae726a9cb93"


def builds(library):
    return {
        "student": digest(student.STUDENT),
        "posterior": digest(student.POSTERIOR),
        "candidate": digest(library),
    }


def worker(assets, library, first, side):
    import numpy as np
    from challenge.agent import Agent

    from benchmarks.backend.v7_score import Shortlist

    start = clock()
    student.check_sources()
    files = builds(library)
    census = inventory()
    with ExitStack() as stack:
        init = clock()
        path, pin = student.validate_asset(census, student.V7, assets)
        require(pin == MODEL, "unexpected weights")
        actor = Agent(assets / path)
        student.check_model(actor, student.V7, pin)
        adapter = None
        if side != "original":
            adapter = Shortlist(actor, pin, library)
            stack.enter_context(adapter.active())
        setup = clock() - init
        result = play(actor, first, side == "audit")
        if side != "audit":
            result["setup_ns"] = setup
    student.check_model(actor, student.V7, pin)
    require(builds(library) == files, "binary drift")
    return dict(
        first=first,
        side=side,
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        model_sha256=pin,
        builds=files,
        elapsed_ns=clock() - start,
        peak_rss_bytes=peak(),
        calls=adapter.calls if adapter else 0,
        scores=adapter.scores if adapter else 0,
        fallbacks=adapter.fallbacks if adapter else 0,
        **result,
    )


def plan(attempt):
    require(type(attempt) is int and attempt in (1, 2), "attempt")
    batches = list(BATCHES)
    if attempt == 2:
        batches.reverse()
    starts = [k for k in batches if k in NEW]
    return batches, [
        (k, side) for k in starts for side in (SIDES if k == starts[0] else SIDES[::-1])
    ]


def verify(row, first, side, ref, files):
    expected = (0, 0, 0) if side == "original" else (ref["calls"], ref["scores"], 0)
    counts = row["calls"], row["scores"], row["fallbacks"]
    require(
        positive(row["first"])
        and (row["first"], row["side"]) == (first, side)
        and (row["python"], row["machine"], row["numpy"]) == ("3.12.12", "arm64", "2.3.5")
        and row["model_sha256"] == MODEL
        and row["builds"] == files
        and positive(row["elapsed_ns"])
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= LIMIT
        and all(type(i) is int for i in counts)
        and counts == expected,
        "V7 worker",
    )
    common = {
        "first",
        "side",
        "python",
        "machine",
        "numpy",
        "model_sha256",
        "builds",
        "calls",
        "scores",
        "fallbacks",
        "elapsed_ns",
        "peak_rss_bytes",
    }
    if side == "audit":
        require(set(row) == common | {"reference"}, "unexpected V7 audit")
    else:
        require(
            set(row) == common | {"setup_ns", "action_sha256", "timing"}
            and row["action_sha256"] == ref["action_sha256"]
            and positive(row["setup_ns"]),
            "V7 trajectory",
        )
        times = row["timing"]
        verify_times(times, ref["steps"])
        require(
            all(positive(v) for k, v in times.items() if k != "samples_ns")
            and row["setup_ns"] + times["total_ns"] <= row["elapsed_ns"],
            "V7 timing",
        )


def references(batches, audits, files):
    from benchmarks.backend.danzero_trial import digest as valid_hash

    require(
        set(files) == {"student", "posterior", "candidate"}
        and all(map(valid_hash, files.values()))
        and len(set(files.values())) == 3,
        "V7 libraries",
    )
    refs = {first: row["reference"] for first, row in zip(batches, audits, strict=True)}
    require(fingerprint([refs[k] for k in BATCHES]) == FROZEN, "frozen V7 trace")
    for row in audits:
        verify(row, row["reference"]["first"], "audit", row["reference"], files)
    return refs


def summarize(attempt, audits, trials, wall_ns):
    batches, order = plan(attempt)
    files = audits[0]["builds"]
    refs = references(batches, audits, files)
    costs = {}
    for (first, side), row in zip(order, trials, strict=True):
        verify(row, first, side, refs[first], files)
        costs[first, side] = row["setup_ns"] + row["timing"]["total_ns"], row["timing"]["p99_ns"]
    elapsed = sum(r["elapsed_ns"] for r in audits + trials)
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "V7 budget")

    def passed(first):
        (a, p), (b, q) = [costs[first, side] for side in SIDES]
        return 10 * b <= 9 * a and 10 * q <= 11 * p

    sources = {
        k: digest(Path(__file__).with_name(k))
        for k in ("v7_score.py", "v7_build.py", "v7_score.cpp", "v7_trial.py")
    }
    return {
        "schema": "playlemma.pp45-v7/v1",
        "attempt": attempt,
        "sources": sources,
        "builds": files,
        "wall_ns": wall_ns,
        "audits": audits,
        "trials": trials,
        "decision": "local_trial" if all(map(passed, NEW)) else "retain_original",
    }


def joint(reports):
    for attempt, r in zip((1, 2), reports, strict=True):
        require(
            positive(r["attempt"])
            and r == summarize(attempt, r["audits"], r["trials"], r["wall_ns"]),
            "V7 report",
        )
    require(reports[0]["builds"] == reports[1]["builds"], "V7 build drift")
    return (
        "local_trial" if all(r["decision"] == "local_trial" for r in reports) else "retain_original"
    )


def run(assets, library, attempt):
    start = clock()
    files = builds(library)

    def process(first, side):
        left = TIMEOUT - (clock() - start) / 1e9
        require(left > 0, "V7 deadline")
        cmd = [
            sys.executable,
            "-Bs",
            "-m",
            "benchmarks.backend.v7_trial",
            str(assets),
            str(library),
            "--worker",
            side,
            "--first",
            str(first),
        ]
        return json.loads(subprocess.check_output(cmd, timeout=left, stderr=subprocess.PIPE))

    batches, order = plan(attempt)
    audits = [process(k, "audit") for k in batches]
    references(batches, audits, files)
    trials = [process(*item) for item in order]
    require(builds(library) == files, "V7 library drift")
    return summarize(attempt, audits, trials, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("library", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--attempt", type=int, choices=(1, 2))
    mode.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--first", type=int, choices=BATCHES)
    args = parser.parse_args()
    if bool(args.first) != bool(args.worker):
        parser.error("only workers use --first")
    data = args.assets.resolve(strict=True)
    image = args.library.resolve(strict=True)
    project = student.ROOT / "projects/pp45"
    require(
        not any(Path(p).resolve().is_relative_to(data) for p in [*sys.path, project, image]),
        "data only",
    )
    sys.path.insert(0, str(project))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    record = (
        worker(data, image, args.first, args.worker)
        if args.worker
        else run(data, image, args.attempt)
    )
    print(json.dumps(record, sort_keys=True, allow_nan=False))
