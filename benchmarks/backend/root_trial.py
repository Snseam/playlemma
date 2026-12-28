"""Isolated PP45 pure policies. Build the unmodified application first."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock
from unittest.mock import patch

from benchmarks.backend import history
from benchmarks.backend.compact import digest
from benchmarks.backend.danzero_trial import LIMIT, peak, positive, verify_times
from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.gd_lookup_trial import fingerprint
from benchmarks.backend.inventory import PP, ROOT, inventory
from benchmarks.backend.root_score import RootScore

CASES = (
    "v8/worlds-0",
    "v9/pure",
    "v11/v12-pure",
    "v12/pure",
    "v12/fit1-e1-pure",
    "v12/fit1-e3-pure",
    "v12/fit1-e6-pure",
    "v12/fit1-e10-pure",
    "v12/r0-e5-pure",
)
FIRST = (92031001, 92032001)
SIDES = ("original", "candidate")
DEALS = 64
TIMEOUT = 240
FROZEN = "f0d5b0971113548baa9f198172fa815c2eeb085a43aa96dec36bcd3d3a199332"


def sources():
    return {
        k: digest(Path(__file__).with_name(k))
        for k in ("root_trial.py", "root_score.py", "root_score.cpp")
    }


def plan(attempt):
    require(type(attempt) is int and attempt in (1, 2), "attempt")
    cases = CASES if attempt == 1 else CASES[::-1]
    starts = FIRST if attempt == 1 else FIRST[::-1]
    return cases, [
        (k, first, side)
        for k in cases
        for first in starts
        for side in (SIDES if first == starts[0] else SIDES[::-1])
    ]


def captured(fn, name):
    # Pure policies never initialize the posterior cell. Read only the root
    # being measured, without forcing unrelated cells in getclosurevars().
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents


def prepare(case, inputs, data, folder):
    from compact import policy as base
    from v10 import policy as nine
    from v12 import player as official
    from v12 import policy

    from arena.pp45_match import player

    pins = {}
    for path, expected in inputs.items():
        source = data / path
        require(source.resolve() == source, "indirect input")
        raw = source.read_bytes()
        pins[path] = sha256(raw).hexdigest()
        require({pins[path]} == set(expected.values()), "wrong asset")
        if (ROOT / path).exists():
            require(digest(ROOT / path) == pins[path], "wrong checkout")
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    # Only data files from the declared manifest. All code and native builds
    # still resolve inside this independent application checkout.
    policy.ROOT = official.ROOT = folder / PP
    if case == CASES[0]:
        actor = partial(base.decide, worlds=0)
    elif case == CASES[1]:
        actor = nine.make({"model": "V9", "mode": "pure"})
    elif case == CASES[3]:
        actor = player("pure")
    else:
        actor = history.factory(case, pins)
    if case in CASES[:2]:
        model = base.network("v8-6.bin")
    else:
        choose = official.load("pure") if case == CASES[3] else actor
        root = captured(choose, "root")
        model = root if case == CASES[2] else captured(root, "player")
    weights = next(
        (p for p in pins if p.endswith(".bin") and "v12_data/" in p), PP + "compact_data/v8-6.bin"
    )
    require(sha256(bytes(model.params)).hexdigest() == pins[weights], "wrong loaded root")
    return actor, model, pins, pins[weights]


@contextmanager
def observe(model):
    from v11.policy import Root

    cls = type(model)
    name = "__call__" if cls is Root else "infer"
    method = getattr(cls, name)
    records = []

    def trace(instance, view, *args, **kw):
        require(instance is model, "wrong root")
        result = method(instance, view, *args, **kw)
        q, rows, features = (result, {}, None) if cls is Root else result
        require(
            features is None
            and len(q) == len(view.actions)
            and all(map(math.isfinite, q))
            and all(r == ([], []) for r in rows.values()),
            "not a pure score batch",
        )
        records.append((bits(q), tuple(rows)))
        return result

    with patch.object(cls, name, trace):
        yield records


def review(actor, model, adapter, first):
    from arena.pp45_match import View, deal

    moves, scores, trace = sha256(), sha256(), sha256()
    steps = calls = count = 0
    for seed in range(first, first + DEALS):
        s = deal(seed)
        for _ in range(61):
            view = View.from_state(s)
            n = len(view.actions)
            with observe(model) as control:
                i = actor(view)
            require(0 <= i < n and len(control) == int(n > 1), "original score calls")
            after = s.play(view.actions[i])
            with adapter.active(), observe(model) as check:
                other = View.from_state(s)
                j = actor(other)
                require(view == other and control == check, "declarations, scores or order")
                require(i == j and after == s.play(other.actions[j]), "trajectory")
            if control:
                raw, ids = control[0]
                scores.update(raw)
                scores.update(repr(ids).encode())
                calls += 1
                count += n
            moves.update(repr(view.actions).encode())
            trace.update(repr((seed, n, i, after)).encode())
            steps += 1
            s = after
            if s.winner is not None:
                trace.update(repr(s.scores).encode())
                break
        else:
            raise ValueError("turn bound")
    return {
        "first": first,
        "steps": steps,
        "calls": calls,
        "scores": count,
        "moves_sha256": moves.hexdigest(),
        "scores_sha256": scores.hexdigest(),
        "trace_sha256": trace.hexdigest(),
    }


def measure(actor, first):
    from arena.pp45_match import View, deal

    samples, trace = [], sha256()
    for seed in range(first, first + DEALS):
        state = deal(seed)
        for _ in range(61):
            start = clock()
            view = View.from_state(state)
            i = actor(view)
            state = state.play(view.actions[i])
            samples.append(clock() - start)
            trace.update(repr((seed, len(view.actions), i, state)).encode())
            if state.winner is not None:
                trace.update(repr(state.scores).encode())
                break
        else:
            raise ValueError("turn bound")
    return {"trace_sha256": trace.hexdigest(), "timing": timing(samples)}


def worker(case, first, side, assets, library):
    import numpy as np
    from v10 import policy as _nine  # noqa: F401
    from v12 import player, policy

    start = clock()
    census = inventory()
    (item,) = (r for r in census["policies"] if r["id"] == "pp45/" + case)
    require(not item["external"], "external model")
    inputs = {p: census["assets"][p]["pins"] for p in item["assets"]}
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        for module in (policy, player):
            stack.enter_context(patch.object(module, "ROOT", module.ROOT))
        init = clock()
        actor, model, pins, root = prepare(case, inputs, assets, Path(tmp))
        adapter = pin = None
        if side != "original":
            pin = digest(library)
            adapter = RootScore(model, root, library)
        if side == "audit":
            batches = [review(actor, model, adapter, k) for k in FIRST]
            result = {"reference": {"assets": pins, "root": root, "batches": batches}}
        else:
            if adapter:
                stack.enter_context(adapter.active())
            setup = clock() - init
            result = dict(first=first, setup_ns=setup, **measure(actor, first))
        require(sha256(bytes(model.params)).hexdigest() == root, "parameter drift")
        if adapter:
            require(digest(library) == pin, "library drift")
    return dict(
        id=case,
        side=side,
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        library_sha256=pin,
        peak_rss_bytes=peak(),
        calls=adapter.calls if adapter else 0,
        scores=adapter.scores if adapter else 0,
        fallbacks=adapter.fallbacks if adapter else 0,
        elapsed_ns=clock() - start,
        **result,
    )


def verify_worker(row, case, side, pin, calls, scores):
    common = {
        "id",
        "side",
        "python",
        "machine",
        "numpy",
        "library_sha256",
        "peak_rss_bytes",
        "elapsed_ns",
        "calls",
        "scores",
        "fallbacks",
    }
    extra = {"reference"} if side == "audit" else {"first", "setup_ns", "trace_sha256", "timing"}
    counts = row["calls"], row["scores"], row["fallbacks"]
    require(
        set(row) == common | extra
        and row["id"] == case
        and row["side"] == side
        and (row["machine"], row["python"], row["numpy"]) == ("arm64", "3.12.12", "2.3.5")
        and row["library_sha256"] == (None if side == "original" else pin)
        and all(type(x) is int for x in counts)
        and counts == ((0, 0, 0) if side == "original" else (calls, scores, 0))
        and positive(row["peak_rss_bytes"])
        and row["peak_rss_bytes"] <= LIMIT
        and positive(row["elapsed_ns"]),
        "root execution or identity",
    )


def verify_audits(cases, audits, pin):
    require(
        isinstance(pin, str) and len(pin) == 64 and set(pin) <= set("0123456789abcdef"),
        "root library",
    )
    refs = {k: r["reference"] for k, r in zip(cases, audits, strict=True)}
    require(fingerprint(refs) == FROZEN, "root reference drift")
    for key, row in zip(cases, audits, strict=True):
        batches = refs[key]["batches"]
        verify_worker(
            row,
            key,
            "audit",
            pin,
            sum(g["calls"] for g in batches),
            sum(g["scores"] for g in batches),
        )
    return refs


def summarize(attempt, audits, trials, wall_ns):
    cases, order = plan(attempt)
    pin = audits[0]["library_sha256"]
    refs = verify_audits(cases, audits, pin)
    elapsed = sum(row["elapsed_ns"] for row in audits)
    costs = {}
    for (key, start, side), row in zip(order, trials, strict=True):
        batch = refs[key]["batches"][FIRST.index(start)]
        verify_worker(row, key, side, pin, batch["calls"], batch["scores"])
        times = row["timing"]
        verify_times(times, batch["steps"])
        require(
            positive(row["first"])
            and row["first"] == start
            and row["trace_sha256"] == batch["trace_sha256"]
            and positive(row["setup_ns"])
            and all(positive(v) for k, v in times.items() if k != "samples_ns"),
            "root timing",
        )
        total = row["setup_ns"] + times["total_ns"]
        require(total <= row["elapsed_ns"], "root worker budget")
        costs[key, start, side] = total, times["p99_ns"]
        elapsed += row["elapsed_ns"]
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "root wall budget")

    def passes(key, start):
        (a, p), (b, q) = (costs[key, start, side] for side in SIDES)
        return 10 * b <= 9 * a and 10 * q <= 11 * p

    return {
        "schema": "playlemma.pp45-root/v1",
        "attempt": attempt,
        "verdict": "pass",
        "library_sha256": pin,
        "wall_ns": wall_ns,
        "sources": sources(),
        "audits": audits,
        "trials": trials,
        "decisions": {
            k: "local_trial" if all(passes(k, i) for i in FIRST) else "retain_original"
            for k in CASES
        },
    }


def joint(reports):
    for attempt, r in zip((1, 2), reports, strict=True):
        require(
            positive(r["attempt"])
            and r == summarize(attempt, r["audits"], r["trials"], r["wall_ns"]),
            "root report",
        )
    require(reports[0]["library_sha256"] == reports[1]["library_sha256"], "root library")
    return {
        k: "local_trial"
        if all(r["decisions"][k] == "local_trial" for r in reports)
        else "retain_original"
        for k in CASES
    }


def run(assets, library, attempt):
    start = clock()
    pin = digest(library)

    def process(key, first, side):
        left = TIMEOUT - (clock() - start) / 1e9
        require(left > 0, "deadline")
        cmd = [
            sys.executable,
            "-Bs",
            "-m",
            "benchmarks.backend.root_trial",
            "--assets",
            str(assets),
            "--library",
            str(library),
            "--worker",
            side,
            "--key",
            key,
            "--first",
            str(first),
        ]
        return json.loads(subprocess.check_output(cmd, timeout=left, stderr=subprocess.PIPE))

    cases, order = plan(attempt)
    audits = [process(k, FIRST[0], "audit") for k in cases]
    verify_audits(cases, audits, pin)
    trials = [process(*item) for item in order]
    require(digest(library) == pin, "library drift")
    return summarize(attempt, audits, trials, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--attempt", type=int, choices=(1, 2))
    mode.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--key", choices=CASES)
    parser.add_argument("--first", type=int, choices=FIRST)
    args = parser.parse_args()
    if any(bool(x) != bool(args.worker) for x in (args.key, args.first)):
        parser.error("only workers use key and first")
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        data = args.assets.resolve(strict=True)
        require(
            not any(Path(p).resolve().is_relative_to(data) for p in [*sys.path, args.library]),
            "data only",
        )
        report = (
            worker(args.key, args.first, args.worker, data, args.library)
            if args.worker
            else run(data, args.library, args.attempt)
        )
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - do not expose local paths in failure logs
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
