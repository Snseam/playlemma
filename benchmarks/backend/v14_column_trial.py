"""Replay the unchanged V14 scorer with optional local column dispatch."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from benchmarks.backend import history, v14_columns, v14_replay, v14_trial
from benchmarks.backend.danzero_trial import digest, positive
from benchmarks.backend.doudizhu import require
from benchmarks.backend.evidence import archived_sources
from benchmarks.backend.v14_replay import CASES, RESULTS, sha
from benchmarks.backend.v14_trial import canonical

CONTROL = "1e8a5e44760d1aec1169b24f0c48bc2f4682ddfd6c0c5d3620a4b78182f9fb21"
PRIOR = (92043001, 92044001)
NEW = (92045001, 92046001)
STARTS = PRIOR + NEW
MODES = ("solo", "pair")
CONTROLS = list(product(CASES, NEW, ("plain",))) + list(product(CASES, STARTS, ("reference",)))
CHECKS = list(product(CASES, STARTS, ("review",))) + list(
    product(CASES, NEW[:1], v14_columns.FAULTS)
)
ORDER = [
    (case, first, mode)
    for case in CASES
    for first in NEW
    for mode in (MODES if first == NEW[0] else MODES[::-1])
]
PLAN = CONTROLS + CHECKS + ORDER + ORDER[::-1]


def sources():
    names = ("v14_columns.py", "v14_column_trial.py", "v14_single_trace.py")
    return {
        **v14_trial.sources(),
        **{"benchmarks/backend/" + name: sha(Path(__file__).with_name(name)) for name in names},
    }


def controls(folder=RESULTS):
    path = folder / "pp45-v14-columns-control.json"
    require(sha(path) == CONTROL, "column control")
    data = json.loads(path.read_bytes())
    rows = data["controls"]
    refs = dict(zip(STARTS, data["prior"] + [r["result"] for r in rows[4:6]], strict=True))
    original = rows[0]["originals"]
    for first, ref in refs.items():
        c = ref["audit"]["counts"]
        require(
            ref["case"] == CASES[0]
            and ref["first"] == first
            and [g["seed"] for g in ref["games"]] == list(range(first, first + 16))
            and ref["rollouts"] == c["sample_cells"] + c.get("singleton_cells", 0)
            and ref["stop"] == c["stop"]
            and c["steps"] == sum(g["steps"] for g in ref["games"])
            and c["steps"] == sum(c.get(k, 0) for k in ("forced", "finish", "single", "calls"))
            and c["calls"]
            == sum(c.get(k, 0) for k in ("unique", "exact", "full", "stop", "singleton_search"))
            and c["copies"] >= c["exact_worlds"] > 0
            and c["scores"] >= 2 * c["calls"] > 0,
            "column control counts",
        )
    for row, (side, case, first) in zip(
        rows, product(("plain", "reference"), CASES, NEW), strict=True
    ):
        v14_trial.verify(row, dict(refs[first], case=case), side, original, None)
    return refs, original


def worker(case, first, mode):
    import numpy  # noqa: F401
    from v14 import blend, focused, packed, select  # noqa: F401

    require((case, first, mode) in PLAN, "column task")
    side = "original" if mode in MODES else "plain" if mode == "plain" else "reference"
    adapter = pin = None
    factory = history.factory

    def bind(*args):
        nonlocal adapter, pin
        actor = factory(*args)
        if mode not in ("solo", "plain", "reference"):
            adapter, pin = v14_columns.attach(stack, actor, mode)
        return actor

    with ExitStack() as stack:
        stack.enter_context(patch.dict(v14_replay.DEALS, dict.fromkeys(STARTS, 16)))
        if side == "reference":
            from benchmarks.backend import v14_trace
            from benchmarks.backend.v14_single_trace import SearchTrace

            stack.enter_context(patch.object(v14_trace, "Trace", SearchTrace))
        stack.enter_context(patch.object(history, "factory", bind))
        cpu = process_time_ns()
        row = v14_replay.worker(case, first, side)
        end = perf_counter_ns()
    close = perf_counter_ns() - end
    cpu = process_time_ns() - cpu
    row["peak_rss_bytes"] = v14_replay.peak()
    session = adapter.session if adapter else None
    return {
        "mode": mode,
        "row": row,
        "cpu_ns": cpu,
        "close_ns": close,
        "replica": pin,
        "splits": session.splits if session else 0,
        "bypassed": session.bypassed if session else 0,
        "failure": session.failure if session else None,
        "recomputed": adapter.recomputed if adapter else 0,
        "cells": adapter.cells if adapter else 0,
        "untouched": adapter.untouched if adapter else 0,
    }


def check(item, task, refs, images):
    case, first, mode = task
    ref = dict(refs[first], case=case)
    side = "original" if mode in MODES else "plain" if mode == "plain" else "reference"
    times = v14_trial.verify(item["row"], ref, side, images, None)
    c = ref["audit"]["counts"]
    segments = c["stop"] + 2 * c["full"]
    normal = mode in ("pair", "review")
    fault = mode in v14_columns.FAULTS
    expected = {
        "mode": mode,
        "replica": images[v14_columns.ROLLER] if normal or fault else None,
        "splits": segments if normal else 0,
        "cells": c["sample_cells"] if normal else 0,
        "untouched": c["exact"] + c.get("singleton_search", 0) if normal or fault else 0,
        "failure": mode if fault else None,
        "bypassed": segments - 1 if fault else 0,
        "recomputed": int(fault),
    }
    require(
        item.keys() == expected.keys() | {"row", "cpu_ns", "close_ns"}
        and canonical({k: item[k] for k in expected}) == canonical(expected),
        "column work",
    )
    close, cpu = item["close_ns"], item["cpu_ns"]
    require(
        positive(close)
        and positive(cpu)
        and item["row"]["elapsed_ns"] + close <= 120 * 10**9
        and cpu <= (2 if normal or fault else 1) * 120 * 10**9,
        "column budget",
    )
    if times:
        return times[0] + close, times[1], cpu


def joint(report, folder=RESULTS, *, archived=False):
    refs, original = controls(folder)
    expected = archived_sources("pp45-v14-columns-trial.json") if archived else sources()
    require(
        set(report) == {"schema", "sources", "engine", "workers"}
        and report["schema"] == "playlemma.v14-columns/v1"
        and report["sources"] == expected
        and report["engine"] == v14_columns.ENGINE,
        "column sources",
    )
    workers = report["workers"]
    require(type(workers) is list and len(workers) == len(PLAN), "column process count")
    images = workers[0]["row"]["originals"]
    require(images.keys() == original.keys() and all(map(digest, images.values())), "column build")
    times = {}
    measured = set()
    for i, (item, task) in enumerate(zip(workers, PLAN, strict=True)):
        stats = check(item, task, refs, images)
        if stats:
            samples = tuple(item["row"]["timing"]["samples_ns"])
            require(samples not in measured, "reused column timing")
            measured.add(samples)
            times[task, i >= len(PLAN) - len(ORDER)] = stats
    decisions = {}
    for case in CASES:
        passed = True
        for first, repeat in product(NEW, (False, True)):
            a, b = (times[(case, first, m), repeat] for m in MODES)
            passed &= all(
                100 * y <= limit * x for x, y, limit in zip(a, b, (90, 110, 150), strict=True)
            )
        decisions[case] = "local_trial" if passed else "retain_original"
    return decisions


def run(full):
    refs, _ = controls()
    require(
        __debug__
        and not (Path.cwd() / ".git").exists()
        and all(
            os.getenv(k) == "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        ),
        "archive or thread settings",
    )
    inputs = sources()
    images = v14_replay.prepare()
    rows = []
    for task in PLAN if full else CONTROLS:
        cmd = [sys.executable, "-Bs", "-m", __spec__.name, "--worker", *map(str, task)]
        item = json.loads(subprocess.check_output(cmd, timeout=120))
        check(item, task, refs, images)
        rows.append(item)
        print(len(rows), *task, "ok", file=sys.stderr, flush=True)
    require(images == v14_replay.images() and inputs == sources(), "column build drift")
    if not full:
        return rows
    report = {
        "schema": "playlemma.v14-columns/v1",
        "sources": inputs,
        "engine": v14_columns.ENGINE,
        "workers": rows,
    }
    print(joint(report), file=sys.stderr)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    group.add_argument("--controls", action="store_true")
    group.add_argument("--trial", action="store_true")
    opts = parser.parse_args()
    if opts.worker:
        case, first, mode = opts.worker
        output = worker(case, int(first), mode)
    else:
        output = run(opts.trial)
    print(canonical(output))
