"""Offline GD108 DanZero self-play. Only the final choice uses Chalkstub.

With the trusted Chalkstub package on PYTHONPATH, from the experiment root:
python -B -m benchmarks.backend.danzero --assets "$ASSETS" --library "$CPU_LIB"
"""

import argparse
import json
import os
import platform
import signal
import sys
from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter_ns
from unittest.mock import patch

from benchmarks.backend import external_audit
from benchmarks.backend.choices import Chooser
from benchmarks.backend.doudizhu import require
from benchmarks.backend.uniform import Uniform
from benchmarks.guandan.frontier import external
from projects.guandan.game import deal
from research.guandan.guard import Guard, applicable

CASES = ("guandan/DanZero/default", "guandan/DanZero/safe")
FIRST, COUNT = 92021001, 2
BUDGET_NS = 180_000_000_000
CHECKPOINT = "dz/q_network.ckpt"
ASSET = external_audit.GD + CHECKPOINT


def load(assets):
    """Authenticate the exact bytes to stage. No supplemental code or cache fallback."""
    require(not Path(gettempdir()).resolve().is_relative_to(assets.resolve()), "unsafe temp root")
    groups, pins = external_audit.declarations()
    require(groups["DanZero DMC"]["required"] == [ASSET], "unexpected DanZero dependency")
    expected = pins[ASSET]
    require(
        len(expected) == 2 and set(expected.values()) == {external.FILES[CHECKPOINT][1]},
        "missing or conflicting DanZero pins",
    )
    with external_audit.regular_file(assets, ASSET) as stream:
        data = stream.read(8 * 1024 * 1024)
        require(not stream.read(1), "oversized DanZero checkpoint")
    digest = sha256(data).hexdigest()
    require(digest == external.FILES[CHECKPOINT][1], "DanZero digest mismatch")
    with TemporaryDirectory() as tmp, patch.object(external, "CACHE", Path(tmp)):
        path = Path(tmp) / CHECKPOINT
        path.parent.mkdir()
        path.write_bytes(data)
        # The local adapter verifies again, then uses pickletools.genops to
        # read twelve fixed-shape float32 buffers without unpickling objects.
        return external.DanZero(), {ASSET: digest}


class Player:
    def __init__(self, model, safe, chooser=None):
        self.chooser = chooser
        self.samples = []
        np = model.np

        # NumPy preserves this view on the result of the final bias addition.
        # All matmuls, activations and the addition still run in DanZero.__call__.
        select = self.select

        class Output(np.ndarray):
            def argmax(self):
                return select(self.view(np.ndarray))

        base = copy(model)
        weight, bias = model.layers[-1]
        base.layers = [*model.layers[:-1], (weight, bias.view(Output))]
        self.actor = Guard(base) if safe else base

    def select(self, q):
        require(
            self.raw is None
            and self.size > 1
            and q.shape == (self.size, 1)
            and q.dtype.str == "<f4",
            "unexpected DanZero scores",
        )
        self.raw = q.tobytes()
        if self.chooser is None:
            self.proposal = int(q.argmax())
        else:
            # Widen binary32 exactly for the order-only comparison.
            self.proposal = self.chooser.pick(q.ravel().tolist())
        return self.proposal

    def step(self, state):
        start = perf_counter_ns()
        obs = state.observe()
        self.size, self.raw, self.proposal = len(obs.moves), None, 0
        index = self.actor(obs)
        require((self.raw is None) == (self.size == 1), "missing or forced DanZero ranking")
        after = state.play(index)
        self.samples.append(perf_counter_ns() - start)
        self.guard_eligible = isinstance(self.actor, Guard) and applicable(obs)
        return self.raw, self.proposal, index, after


def compare(case, model, hashes, backend, deadline, *, deals=None):
    require(case in CASES, "unexpected DanZero configuration")
    safe = case.endswith("/safe")
    chooser = Chooser(backend)
    players = {"original": Player(model, safe), "candidate": Player(model, safe, chooser)}
    games = []
    if deals is None:
        deals = [(FIRST + i, 2 + i) for i in range(COUNT)]
    for offset, (seed, level) in enumerate(deals):
        states = {k: deal(seed, level) for k in players}
        trace = sha256()
        steps = calls = scores = eligible = corrections = 0
        ties_before = chooser.ties
        while states["original"].turn is not None:
            require(perf_counter_ns() < deadline and steps < 440, "DanZero replay limit")
            results = {}
            for side in players if offset == 0 else reversed(players):
                results[side] = players[side].step(states[side])
                states[side] = results[side][-1]
            require(
                results["original"] == results["candidate"],
                f"DanZero score, proposal, action or successor mismatch at {case}/{seed}/{steps}",
            )
            raw, proposal, index, after = results["original"]
            trace.update(repr((raw, proposal, index, after)).encode())
            steps += 1
            eligible += players["original"].guard_eligible
            corrections += proposal != index
            if raw is not None:
                calls += 1
                scores += len(raw) // 4
        left, right = states.values()
        require(
            left.order == right.order and left.scores == right.scores and sum(left.scores) == 0,
            "DanZero settlement mismatch",
        )
        games.append(
            {
                "seed": seed,
                "level": level,
                "steps": steps,
                "order": left.order,
                "scores": left.scores,
                "calls": calls,
                "verified_scores": scores,
                "ties": chooser.ties - ties_before,
                "guard_eligible": eligible,
                "guard_corrections": corrections,
                "trace_sha256": trace.hexdigest(),
            }
        )
    require(
        chooser.calls == sum(g["calls"] for g in games) > 0
        and chooser.cells == sum(g["verified_scores"] for g in games),
        "incomplete DanZero ranking coverage",
    )
    return {
        "id": case,
        "games": games,
        "native_calls": chooser.calls,
        "keys": chooser.cells,
        "ties": chooser.ties,
        "timing_ns": {k: p.samples for k, p in players.items()},
        "assets": hashes,
        "coverage": "partial",
        "scope": "final_argmax_only",
        "decision": "retain_original",
    }


def run(assets, library):
    start = perf_counter_ns()
    deadline = start + BUDGET_NS
    root = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path),
        "asset tree must not be on the import path",
    )
    require(not library.resolve(strict=True).is_relative_to(root), "library in asset tree")
    model, hashes = load(assets)
    from chalkstub.cpu import NativeCPU

    pin = sha256(library.read_bytes()).hexdigest()
    backend = Uniform(NativeCPU(library))
    trials = [compare(case, model, hashes, backend, deadline) for case in CASES]
    require(pin == sha256(library.read_bytes()).hexdigest(), "library drift")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "DanZero batch time limit")
    return {
        "schema": "playlemma.danzero/v1",
        "equivalence": "pass",
        "scope": "Original float32 network and Guard. Shared caches. Compatibility only.",
        "library_sha256": pin,
        "python": platform.python_version(),
        "numpy": model.np.__version__,
        "machine": platform.machine(),
        "trials": trials,
        "elapsed_ns": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    signal.alarm(BUDGET_NS // 1_000_000_000)
    try:
        print(json.dumps(run(args.assets, args.library), sort_keys=True, allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError, LookupError) as exc:
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
