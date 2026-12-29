"""Pair each V14 variant with its own unchanged original in fresh processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.backend.danzero_trial import digest, positive, verify_times
from benchmarks.backend.doudizhu import require
from benchmarks.backend.evidence import archived_sources
from benchmarks.backend.inventory import PP, ROOT
from benchmarks.backend.v14_replay import CASES, DEALS, RESULTS, baseline, images, prepare, sha

CONTROL = "9c3fca7e21247ec175ac599aa92cc936bde3764c86912c81c735c9d911149bb3"
RUNTIME = {"python": "3.12.12", "machine": "arm64", "numpy": "2.3.5"}
HIST, A, B = DEALS
CONTROLS = [
    (case, first, side) for side in ("plain", "reference") for case in CASES for first in DEALS
]
CHECKS = [(case, first, "review") for case in CASES for first in DEALS] + [
    (case, A, side) for case in CASES for side in ("capacity", "missing")
]
ORDER = [
    (case, first, side)
    for case in CASES
    for first, side in ((A, "original"), (A, "candidate"), (B, "candidate"), (B, "original"))
]
SCHEDULE = CONTROLS + CHECKS + ORDER + ORDER[::-1]
LINKED = ("candidate", "capacity", "review")
TIMEOUT = 120


def sources():
    runner = (
        "history.py",
        "root_score.cpp",
        "root_score.py",
        "v14_replay.py",
        "v14_trace.py",
        "v14_support.py",
        "v14_trial.py",
    )
    paths = ["benchmarks/backend/" + name for name in runner]
    paths.extend(
        PP + name
        for name in (
            "pp45/engine.py",
            "pp45/player.py",
            "pp45/belief.py",
            "compact/policy.py",
            "compact/nine.py",
            "compact/fast.cpp",
            "challenge/student.py",
            "challenge/student.cpp",
            "challenge/encode.hpp",
            "challenge/rules.hpp",
            "v11/filter.py",
            "v11/ending.py",
            "v11/ending.cpp",
            "v11/policy.py",
            "v11/posterior.py",
            "v12/accelerator.py",
            "v12/accelerator.cpp",
            "v12/deep.py",
            "v13/evidence.py",
            "v13/features.cpp",
            "v14/player.py",
            "v14/packed.py",
            "v14/focused.py",
            "v14/inputs.py",
            "v14/history.cpp",
            "gpu/sample_fast.py",
        )
    )
    return {name: sha(ROOT / name) for name in paths}


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verify(row, ref, side, originals, library):
    timed = side in ("original", "candidate")
    native = side in ("review", "candidate")
    counts = ref["audit"]["counts"]
    expected = {
        **RUNTIME,
        "side": side,
        "originals": originals,
        "library": library if side in LINKED else None,
        "calls": counts["calls"] if native else 0,
        "scores": counts["scores"] if native else 0,
        "fallbacks": counts["calls"] if side in ("capacity", "missing") else 0,
        "result": {k: v for k, v in ref.items() if k != "audit"}
        if timed or side == "plain"
        else ref,
    }
    extra = {"elapsed_ns", "peak_rss_bytes"}
    if timed:
        extra.update(("setup_ns", "timing"))
    require(
        row.keys() == expected.keys() | extra
        and canonical({k: row[k] for k in expected}) == canonical(expected),
        "V14 replay " + side,
    )
    require(
        positive(row["elapsed_ns"])
        and row["elapsed_ns"] <= TIMEOUT * 10**9
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= 512 * 2**20,
        "V14 process budget",
    )
    if timed:
        times = row["timing"]
        verify_times(times, counts["steps"])
        require(
            positive(row["setup_ns"])
            and all(positive(v) for k, v in times.items() if k != "samples_ns"),
            "V14 setup or percentile",
        )
        total = row["setup_ns"] + times["total_ns"]
        require(total <= row["elapsed_ns"], "V14 elapsed")
        return total, times["p99_ns"]


def controls(folder=RESULTS):
    path = folder / "pp45-v14-control.json"
    require(sha(path) == CONTROL, "V14 frozen control")
    old = baseline(folder)[1]
    rows = json.loads(path.read_bytes())
    originals = rows[0]["originals"]
    refs = {}
    for row, (case, first, side) in zip(rows, CONTROLS, strict=True):
        if side == "reference":
            ref = row["result"]
            c = ref["audit"]["counts"]
            require(
                ref["case"] == case
                and ref["first"] == first
                and (first != HIST or ref["games"] == old[case]["games"])
                and c["steps"] == sum(g["steps"] for g in ref["games"])
                and c["calls"] == sum(c[k] for k in ("full", "stop", "unique", "exact"))
                and c["sample_cells"] == ref["rollouts"]
                and c["stop"] == ref["stop"]
                and c["copies"] >= c["exact_worlds"] > 0
                and c["scores"] >= 2 * c["calls"] > 0,
                "V14 history or counts",
            )
            refs[case, first] = ref
            require(ref == dict(refs[CASES[0], first], case=case), "V14 packed control")
    for row, (case, first, side) in zip(rows, CONTROLS, strict=True):
        verify(row, refs[case, first], side, originals, None)
    return refs, originals


def joint(report, folder=RESULTS, *, archived=False):
    refs, builds = controls(folder)
    expected = archived_sources("pp45-v14-trial.json") if archived else sources()
    require(
        set(report) == {"schema", "sources", "library_sha256", "workers"}
        and report["schema"] == "playlemma.v14/v1"
        and report["sources"] == expected,
        "V14 sources",
    )
    library = report["library_sha256"]
    rows = report["workers"]
    require(type(rows) is list and len(rows) == len(SCHEDULE), "V14 process count")
    originals = rows[0]["originals"]
    require(
        originals.keys() == builds.keys()
        and all(map(digest, originals.values()))
        and digest(library)
        and library not in originals.values(),
        "V14 build",
    )
    measured = set()
    times = {}
    for index, (row, (case, first, side)) in enumerate(zip(rows, SCHEDULE, strict=True)):
        result = verify(row, refs[case, first], side, originals, library)
        if result:
            record = tuple(row["timing"]["samples_ns"])
            require(record not in measured, "duplicate V14 samples")
            measured.add(record)
            repeat = index >= len(SCHEDULE) - len(ORDER)
            times[case, first, repeat, side] = result
    decisions = {}
    for case in CASES:
        checks = []
        for first in (A, B):
            for repeat in (False, True):
                original, candidate = (
                    times[case, first, repeat, side] for side in ("original", "candidate")
                )
                checks.append(
                    10 * candidate[0] <= 9 * original[0] and 10 * candidate[1] <= 11 * original[1]
                )
        decisions[case] = "local_trial" if all(checks) else "retain_original"
    return decisions


def run(library=None):
    refs, builds = controls()
    original = prepare()
    require(original.keys() == builds.keys(), "V14 images")
    inputs = sources()
    pin = sha(library) if library else None
    rows = []
    for case, first, side in SCHEDULE if library else CONTROLS:
        cmd = [sys.executable, "-Bs", "-m", "benchmarks.backend.v14_replay", case, str(first), side]
        if side in LINKED:
            cmd.append(str(library))
        row = json.loads(subprocess.check_output(cmd, timeout=TIMEOUT))
        verify(row, refs[case, first], side, original, pin)
        rows.append(row)
        print(len(rows), case, first, side, "ok", file=sys.stderr, flush=True)
    require(images() == original and inputs == sources(), "V14 build changed")
    if not library:
        return rows
    report = {
        "schema": "playlemma.v14/v1",
        "sources": inputs,
        "library_sha256": pin,
        "workers": rows,
    }
    print(joint(report), file=sys.stderr)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--controls", action="store_true")
    args.add_argument("--library", type=Path)
    options = parser.parse_args()
    result = run(options.library.resolve(strict=True) if options.library else None)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
