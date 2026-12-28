"""Isolated V14 games. Only the original policy sees the public View."""

import json
import os
import platform
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from benchmarks.backend import history
from benchmarks.backend.danzero_trial import peak
from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.inventory import PP, ROOT
from benchmarks.backend.root_score import RootScore

CASES = ("dev6", "dev6-packed")
DEALS = {92005001: 4, 92041001: 8, 92042001: 8}
HISTORY = "7beabe8b4a32216534751ea7ddc503a613931029359a3e63d3310ca0ff05f5d8"
RESULTS = Path(__file__).parent / "results"
ROOT_NET = PP + "v12_data/imit/e7.bin"
ROLLER = PP + "v12_data/roller/e11.bin"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def baseline(folder=RESULTS):
    data = (folder / "history.json").read_bytes()
    require(sha256(data).hexdigest() == HISTORY, "V14 history")
    players = {row["player"]: row for row in json.loads(data)["players"]}
    rows = {case: players["pp45/v14/" + case] for case in CASES}
    pins = rows[CASES[0]]["assets"]
    require(len(pins) == 14 and pins == rows[CASES[1]]["assets"], "V14 assets")
    return pins, rows


def check_inputs(pins):
    for name, pin in pins.items():
        f = ROOT / name
        require(f.resolve() == f and f.is_file() and sha(f) == pin, "V14 asset " + name)


def images():
    base = ROOT / PP
    files = {}
    for pattern in (
        "compact/cache/player.so",
        "gpu/cache/sample_fast.so",
        "v11/cache/ending.so",
        "v11/cache/posterior-*.so",
        "v12/cache/accel-*.so",
        "v13/cache/features-*.so",
        "v14_data/cache/signal-*.so",
    ):
        (path,) = base.glob(pattern)
        require(path.resolve() == path, "indirect library")
        files[pattern] = sha(path)
    return files


def prepare():
    """Precompile lazy feature libraries only in the caller's disposable archive."""
    require(__debug__ and not (ROOT / ".git").exists(), "use a fresh archive without -O")
    check_inputs(baseline()[0])
    from v13 import evidence
    from v14 import inputs

    inputs.lib()
    evidence.model()
    return images()


def worker(case, first, side, library=None):
    import numpy as np
    from pp45.engine import deal
    from pp45.player import View
    from v14 import blend, focused, packed, select  # noqa: F401

    require(__debug__ and not sys.flags.optimize, "V14 needs assertions enabled")
    require(case in CASES and first in DEALS, "V14 batch")
    require(
        side in ("plain", "reference", "original", "candidate", "review", "capacity", "missing"),
        "V14 side",
    )
    observe = side in ("reference", "review", "capacity", "missing")
    switched = side in ("candidate", "review", "capacity", "missing")
    require((library is not None) == (switched and side != "missing"), "V14 library")
    require(
        all(
            os.environ.get(k) == "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        ),
        "V14 threads",
    )
    start = clock()
    pins, old = baseline()
    check_inputs(pins)
    builds = images()
    pin = sha(library) if library else None
    trace = sha256()
    samples, games = [], []
    with ExitStack() as stack:
        begin = clock()
        actor = history.factory("v14/" + case, pins)
        require(
            actor.stop == 192 and actor.guard == 4.5 and actor.limit == 3 and not actor.early,
            "dev6 configuration",
        )
        adapter = None
        if switched:
            adapter = RootScore(
                actor.root, pins[ROOT_NET], library, capacity=1 if side == "capacity" else 4096
            )
            stack.enter_context(adapter.active())
        setup = clock() - begin
        if observe:
            from benchmarks.backend.v14_trace import Trace

            observer = Trace(actor, case)
            observer.bind(stack)
        require(
            sha256(bytes(actor.root.params)).hexdigest() == pins[ROOT_NET]
            and sha256(actor.buf).hexdigest() == pins[ROLLER],
            "V14 binding",
        )
        for seed in range(first, first + DEALS[first]):
            state = deal(seed)
            for step in range(1, 62):
                if observe:
                    observer.begin()
                begin = clock()
                v = View.from_state(state)
                i = actor(v)
                require(type(i) is int and 0 <= i < len(v.actions), "V14 illegal action")
                state = state.play(v.actions[i])
                samples.append(clock() - begin)
                counts = actor.counts
                if observe:
                    observer.complete(v, i)
                trace.update(repr((seed, v, i, state, counts["rollouts"], counts["stop"])).encode())
                if state.winner is not None:
                    require(sum(state.scores) == 0, "V14 settlement")
                    trace.update(repr(state.scores).encode())
                    games.append({"seed": seed, "steps": step, "scores": list(state.scores)})
                    break
            else:
                raise ValueError("V14 turn bound")
        if first == min(DEALS):
            require(games == old[case]["games"], "V14 historical games")
        require(
            sha256(bytes(actor.root.params)).hexdigest() == pins[ROOT_NET]
            and sha256(actor.buf).hexdigest() == pins[ROLLER],
            "V14 weight drift",
        )
        report = {
            "case": case,
            "first": first,
            "games": games,
            "trace": trace.hexdigest(),
            "rollouts": counts["rollouts"],
            "stop": counts["stop"],
        }
        if observe:
            report["audit"] = observer.snapshot()
    require(images() == builds and (not library or pin == sha(library)), "V14 binary drift")
    check_inputs(pins)
    row = {
        "side": side,
        "result": report,
        "originals": builds,
        "library": pin,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "calls": adapter.calls if adapter else 0,
        "scores": adapter.scores if adapter else 0,
        "fallbacks": adapter.fallbacks if adapter else 0,
        "elapsed_ns": clock() - start,
        "peak_rss_bytes": peak(),
    }
    if side in ("original", "candidate"):
        row.update(setup_ns=setup, timing=timing(samples))
    return row


if __name__ == "__main__":
    case, first, side, *lib = sys.argv[1:]
    print(
        json.dumps(worker(case, int(first), side, Path(lib[0]) if lib else None), allow_nan=False)
    )
