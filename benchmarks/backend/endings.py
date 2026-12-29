"""Target two rare control-flow branches. Never use these deals for rates or timing gates."""

import argparse
import json
import os
import platform
import signal
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmarks.backend import danzero, dz_choice, inventory
from benchmarks.backend.doudizhu import require
from benchmarks.backend.uniform import Uniform

PLAN_SEED = 510262
TICKETS = 610041
FIRST, LIMIT = 92022001, 64
BUDGET_NS = 180_000_000_000


def run(assets, library):
    start = perf_counter_ns()
    deadline = start + BUDGET_NS
    root = assets.resolve(strict=True)
    tmp_root = Path("/tmp").resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path)
        and not tmp_root.is_relative_to(root)
        and not library.resolve(strict=True).is_relative_to(root),
        "unsafe input paths",
    )
    import numpy as np
    from chalkstub.cpu import NativeCPU

    pin = sha256(library.read_bytes()).hexdigest()
    backend = Uniform(NativeCPU(library))
    row = next(row for row in inventory.doudizhu() if row["id"] == dz_choice.EQUILIBRIUM)
    with TemporaryDirectory(dir=tmp_root) as tmp:
        groups, verified, issues = dz_choice.stage(assets, Path(tmp))
        paths = [p for group in row["external"] for p in groups[group]["required"]]
        require(not set(paths).intersection(issues), "unverified V6 weights")
        with dz_choice.models(Path(tmp)) as rival:
            plan = dz_choice.compare(
                row,
                {p: verified[p] for p in paths},
                backend,
                rival,
                deadline,
                seeds=[PLAN_SEED],
                ticket_seed=TICKETS,
            )
    model, hashes = danzero.load(assets)
    screen = []
    for offset in range(LIMIT):
        seed, level = FIRST + offset, 2 + offset % 13
        guard = danzero.compare(
            danzero.CASES[1], model, hashes, backend, deadline, deals=[(seed, level)]
        )
        game = guard["games"][0]
        screen.append(game)
        if game["guard_corrections"]:
            break
    elapsed = perf_counter_ns() - start
    require(
        sha256(library.read_bytes()).hexdigest() == pin and elapsed <= BUDGET_NS, "drift or timeout"
    )
    covered = plan["games"][0]["plan_actions"] > 0 and screen[-1]["guard_corrections"] > 0
    return {
        "schema": "playlemma.endings/v1",
        "equivalence": "pass" if covered else "incomplete",
        "scope": "Targeted branch replay. Excluded from primary samples, rates and performance.",
        "library_sha256": pin,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ticket_seed": TICKETS,
        "guard_screen": screen,
        "trials": [plan, guard],
        "elapsed_ns": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    signal.alarm(BUDGET_NS // 10**9)
    report = run(args.assets, args.library)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
