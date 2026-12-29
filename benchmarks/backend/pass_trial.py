"""Check the original, its ordered-dot replacement and an unbound fallback."""

import argparse
import json
import platform
import subprocess
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from benchmarks.backend import pass_replay, pass_score
from benchmarks.backend.danzero_trial import digest, peak, positive, verify_times
from benchmarks.backend.doudizhu import require
from benchmarks.backend.evidence import archived_sources
from benchmarks.backend.inventory import PP, ROOT
from benchmarks.backend.pass_replay import STARTS, play

POLICY = "pp45/phase2/v4plain"
HISTORY = "72dae0e64407ce66c713362500af2b4930d7a7a604947ef7949c7ef5aa467fdf"
CONTROL = "92becbdae27b2ecc1dfa36259048af22868f5a5b6b30363744ed4dbee4b06219"
RESULTS = Path(__file__).with_name("results")
TIMEOUT = 120
AUDITS = [(first, side) for side in ("original", "candidate") for first in STARTS] + [
    (STARTS[0], "missing")
]
PAIRS = [
    (STARTS[1], "original"),
    (STARTS[1], "candidate"),
    (STARTS[2], "candidate"),
    (STARTS[2], "original"),
]


def fingerprint(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sources():
    base = ROOT / PP
    files = [Path(__file__), Path(pass_replay.__file__), Path(pass_score.__file__)]
    files += [
        base / name
        for name in (
            "pp45/engine.py",
            "pp45/player.py",
            "pp45/forecast.py",
            "pp45/belief.py",
            "pp45/oracle.py",
            "phase2/stronger.py",
            "phase2/strategy.py",
            "phase2/late.py",
        )
    ]
    return {p.name: sha(p) for p in files}


def controls(folder=RESULTS):
    path = folder / "pp45-pass-control.json"
    prior = folder / "phase2.json"
    require(sha(path) == CONTROL and sha(prior) == HISTORY, "pass-search baseline")
    data = json.loads(path.read_bytes())
    old = next(t for t in json.loads(prior.read_bytes())["trials"] if t["id"] == POLICY)
    require(
        tuple(r["first"] for r in data) == STARTS
        and all(old[k] == data[0][k] for k in ("modes", "games"))
        and all(r["calls"] > r["mixed"] > 0 and r["modes"]["pass-search"] > 0 for r in data),
        "pass-search history",
    )
    return {r["first"]: r for r in data}


def worker(first, side, audit, library):
    from chalkstub import dense

    require(side in ("original", "candidate", "missing"), "pass-search side")
    start = clock()
    identity = sha(library), sha(dense.__file__)
    begin = clock()
    scorer = None
    if side == "candidate":
        scorer = pass_score.PassScore(partial(dense.NativeOrderedLinear, library))
    elif side == "missing":
        scorer = pass_score.PassScore(None)
    result = play(first, scorer, audit=audit, setup_start=begin)
    setup = result.pop("setup_ns")
    require(identity == (sha(library), sha(dense.__file__)), "backend changed")
    return {
        "side": side,
        "audit": audit,
        "result": result,
        "setup_ns": setup,
        "elapsed_ns": clock() - start,
        "peak_rss_bytes": peak(),
        "native_calls": scorer.calls if scorer else 0,
        "fallbacks": scorer.fallbacks if scorer else 0,
        "library_sha256": identity[0],
        "backend_sha256": identity[1],
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def verify(row, ref, side, audit, identity):
    calls = ref["calls"]
    expected = {
        **identity,
        "side": side,
        "audit": audit,
        "native_calls": calls if side == "candidate" else 0,
        "fallbacks": calls if side == "missing" else 0,
    }
    require(
        row.keys() == expected.keys() | {"result", "setup_ns", "elapsed_ns", "peak_rss_bytes"}
        and fingerprint({k: row[k] for k in expected}) == fingerprint(expected)
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= 2**30
        and positive(row["setup_ns"])
        and positive(row["elapsed_ns"])
        and row["setup_ns"] <= row["elapsed_ns"] <= TIMEOUT * 10**9,
        "pass-search worker",
    )
    result = row["result"]
    if audit:
        require(fingerprint(result) == fingerprint(ref), "pass-search score or trace")
        return
    steps = sum(g["steps"] for g in ref["games"])
    trace = {k: ref[k] for k in ("first", "games", "modes", "trace_sha256")}
    require(
        result.keys() == trace.keys() | {"timing"}
        and fingerprint({k: result[k] for k in trace}) == fingerprint(trace),
        "pass-search trajectory",
    )
    times = result["timing"]
    verify_times(times, steps)
    require(all(positive(v) for k, v in times.items() if k != "samples_ns"), "pass-search times")
    total = row["setup_ns"] + times["total_ns"]
    require(total <= row["elapsed_ns"], "pass-search elapsed")
    return total, times["p99_ns"]


def gate(original, candidate):
    return 10 * candidate[0] <= 9 * original[0] and 10 * candidate[1] <= 11 * original[1]


def joint(report, folder=RESULTS, *, archived=False):
    frozen = controls(folder)
    expected = archived_sources("pp45-pass-trial.json") if archived else sources()
    require(
        set(report) == {"schema", "sources", "identity", "workers"}
        and report["schema"] == "playlemma.pass-search/v1"
        and report["sources"] == expected,
        "pass-search sources",
    )
    identity = report["identity"]
    require(
        set(identity) == {"library_sha256", "backend_sha256", "python", "machine"}
        and digest(identity["library_sha256"])
        and digest(identity["backend_sha256"])
        and identity["python"] == "3.12.12"
        and identity["machine"] == "arm64",
        "pass-search build",
    )
    rows = report["workers"]
    require(type(rows) is list and len(rows) == len(AUDITS) + 2 * len(PAIRS), "pass-search count")
    workers = iter(rows)
    for first, side in AUDITS:
        verify(next(workers), frozen[first], side, True, identity)
    checks = []
    for order in (PAIRS, PAIRS[::-1]):
        times = {}
        for first, side in order:
            times[first, side] = verify(next(workers), frozen[first], side, False, identity)
        for first in STARTS[1:]:
            checks.append(gate(times[first, "original"], times[first, "candidate"]))
    return "local_trial" if all(checks) else "retain_original"


def run(library):
    from chalkstub import dense

    frozen = controls()
    identity = {
        "library_sha256": sha(library),
        "backend_sha256": sha(dense.__file__),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    report = {
        "schema": "playlemma.pass-search/v1",
        "identity": identity,
        "sources": sources(),
        "workers": [],
    }
    for audit, requests in ((True, AUDITS), (False, PAIRS), (False, PAIRS[::-1])):
        for first, side in requests:
            cmd = [
                sys.executable,
                "-BS",
                "-m",
                "benchmarks.backend.pass_trial",
                str(library),
                "--first",
                str(first),
                "--side",
                side,
            ]
            if audit:
                cmd.append("--audit")
            row = json.loads(subprocess.check_output(cmd, timeout=TIMEOUT))
            verify(row, frozen[first], side, audit, identity)
            report["workers"].append(row)
        print("verified", "audit" if audit else "timing", file=sys.stderr, flush=True)
    print(joint(report), file=sys.stderr)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--first", type=int, choices=STARTS)
    parser.add_argument("--side", choices=("original", "candidate", "missing"))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    path = args.library.resolve(strict=True)
    result = run(path) if args.first is None else worker(args.first, args.side, args.audit, path)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
