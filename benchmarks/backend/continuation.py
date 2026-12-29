"""Offline PP45 V9/V10 replay. Replace only sums of real continuation rows."""

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from inspect import getclosurevars
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from benchmarks.backend import compact
from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.inventory import PP, ROOT, inspect_asset, inventory
from benchmarks.backend.uniform import Uniform

FIRST, COUNT = 92015001, 4
CASES = ("v9/pure", "v9/strict", "v9/time", "v10/M-deep", "v10/L-deep")
BUDGET_NS = 180_000_000_000
SMALL = PP + "compact_data/small-5.bin"
SPEC = PP + "v10_data/devspec2.json"
QUICK = ROOT / PP / "compact/cache/quick.so"


def stage(census, case, assets, folder):
    """Use only explicit data files. Never search the asset directory for application code."""
    require(case in CASES, "unknown continuation case")
    (row,) = (r for r in census["policies"] if r["id"] == "pp45/" + case)
    version, name = case.split("/")
    if version == "v9":
        expected, entry = [compact.ASSET, SMALL], "v10/policy.py:make"
    else:
        expected = [SPEC, PP + f"v10_data/round2/{name}/weights.npz", SMALL]
        entry = "v10/player.py:choose"
    require(
        row["entrypoint"] == PP + entry and row["assets"] == expected and not row["external"],
        "unexpected continuation policy",
    )
    hashes, sources = {}, {}
    for path in expected:
        asset = census["assets"][path]
        pins = asset["pins"]
        required = {PP + "SHA256SUMS.json"}
        if path.endswith(".npz"):
            required.add("manifests/assets.json")
        require(required <= pins.keys() and len(set(pins.values())) == 1, "bad pins")
        source = ROOT
        if asset["integrity"] == "missing" and assets is not None:
            source = assets.resolve(strict=True)
            asset = inspect_asset(source, path, pins)
        require(
            asset["integrity"] == "verified" and set(pins.values()) == {asset["sha256"]},
            "missing or unverified asset",
        )
        sources[path] = source / path
        target = folder / path
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(sources[path], target)
        hashes[path] = compact.digest(target)
        require(hashes[path] == asset["sha256"], "copy differs from locked asset")
    if version == "v10":
        cfg = json.loads((folder / SPEC).read_bytes())[name]
        require(
            cfg["model"] == name
            and cfg["mode"] == "time"
            and PP + cfg["path"] == expected[1]
            and cfg["sha256"] == hashes[expected[1]],
            "wrong V10 model configuration",
        )
    return hashes, sources


class Probe:
    """One decision. Rows are consumed in shortlist index order, not dict insertion order."""

    def __init__(self, cpu=None):
        self.cpu = cpu
        self.network = self.raw = None
        self.rows = self.native = ()
        self.sums = []

    def capture(self, view, hands, top, result):
        q, rows, _ = result
        width = len(hands)
        require(
            self.raw is None
            and width > 0
            and len(q) == len(view.actions) == top > 0
            and all(type(x) is float and math.isfinite(x) for x in q)
            and set(rows) == set(range(top))
            and all(type(i) is int for i in rows),
            "invalid continuation shortlist",
        )
        for pts, signs in rows.values():
            require(
                type(pts) is type(signs) is list
                and len(pts) == len(signs) == width
                and all(type(x) is int and abs(x) <= 100 for x in pts)
                and all(type(x) is int and x in (-1, 1) for x in signs),
                "invalid integer continuation",
            )
        self.rows = tuple(row for i in range(top) for row in rows[i])
        require(len(set(map(id, self.rows))) == 2 * top, "aliased continuation")
        self.raw = (view, tuple(hands), bits(q), tuple(map(tuple, self.rows)))
        return result

    def batch(self):
        width = len(self.rows[0])
        names = tuple(map(str, range(len(self.rows) // 2)))
        results = self.cpu.solve_batch([(i, names, [1] * width, self.rows[i::2]) for i in (0, 1)])
        require(len(results) == 2, "wrong channel count")
        for result in results:
            require(
                type(result.denominator) is int
                and result.denominator == width
                and len(result.numerators) == len(names)
                and all(type(x) is int for x in result.numerators),
                "invalid native reduction",
            )
        points, signs = results
        return tuple(
            x for pair in zip(points.numerators, signs.numerators, strict=True) for x in pair
        )

    def reduce(self, data, *args, **kwargs):
        if args or kwargs or not any(data is row for row in self.rows):
            return sum(data, *args, **kwargs)
        i = len(self.sums)
        require(i < len(self.rows) and data is self.rows[i], "unexpected sum order")
        if self.cpu is None:
            total = sum(data)
        else:
            if not self.native:
                self.native = self.batch()
            total = self.native[i]
        self.sums.append(total)
        return total

    def verify(self, original):
        require(self.network == original.network and self.raw == original.raw, "raw trace differs")
        require(
            len(self.native) == len(self.rows) == len(original.rows)
            and tuple(self.sums) == self.native == tuple(original.sums),
            "missing or changed integer sum",
        )
        for probe in (self, original):
            if probe.raw is not None:
                require(tuple(map(tuple, probe.rows)) == probe.raw[-1], "continuation mutated")
                require(tuple(map(sum, probe.raw[-1])) == self.native, "wrong continuation sums")

    @contextmanager
    def instrument(self, module, model, roller):
        from compact import nine, quick

        v9 = module is quick
        method = "infer" if v9 else "__call__"
        predict = getattr(type(model), method)
        infer = nine.Continuation.infer

        def record(net, *args, **kwargs):
            require(net is model and self.network is None, "unexpected primary model")
            result = predict(net, *args, **kwargs)
            if v9:
                q = result[0]
                require(
                    len(q) == len(args[0].actions) and all(map(math.isfinite, q)), "bad V9 scores"
                )
                self.network = bits(q)
            else:
                require(
                    result.shape == (len(args[3]), 3) and all(map(math.isfinite, result.flat)),
                    "bad V10 scores",
                )
                self.network = result.tobytes()
            return result

        def observe(net, view, hands, top):
            require(net is roller, "unexpected continuation model")
            return self.capture(view, hands, top, infer(net, view, hands, top))

        require(getattr(module, "sum", sum) is sum, "unexpected sum implementation")
        with (
            patch.object(type(model), method, record),
            patch.object(nine.Continuation, "infer", observe),
            patch.object(module, "sum", self.reduce, create=True),
        ):
            yield


def compare(case, actor, module, model, roller, cpu):
    from pp45.engine import deal
    from pp45.player import View

    times = {"original": [], "candidate": []}
    games = []
    calls = batches = sums = cells = 0
    for seed in range(FIRST, FIRST + COUNT):
        state = deal(seed)
        steps = 0
        trace = sha256()
        while state.winner is None:
            probes = {"original": Probe(), "candidate": Probe(cpu)}
            decisions = []
            for side in times if seed % 2 else reversed(times):
                with probes[side].instrument(module, model, roller):
                    start = perf_counter_ns()
                    view = View.from_state(state)
                    index = actor(view)
                    require(type(index) is int and 0 <= index < len(view.actions), "illegal action")
                    move = view.actions[index]
                    after = state.play(move)
                    times[side].append(perf_counter_ns() - start)
                decisions.append((index, move, after))
            candidate = probes["candidate"]
            candidate.verify(probes["original"])
            require(decisions[0] == decisions[1], "action or successor differs")
            calls += candidate.network is not None
            batches += bool(candidate.native)
            sums += len(candidate.sums)
            cells += sum(map(len, candidate.rows))
            trace.update(
                repr((decisions[0], candidate.network, candidate.raw, candidate.sums)).encode()
            )
            state = decisions[0][2]
            steps += 1
        require(state.scores == decisions[1][2].scores, "settlement differs")
        games.append(
            {
                "seed": seed,
                "steps": steps,
                "winner": state.winner,
                "scores": state.scores,
                "trace_sha256": trace.hexdigest(),
            }
        )
    require(0 < calls and batches <= calls and bool(batches) == (case != "v9/pure"), "bad coverage")
    return {
        "player": "pp45/" + case,
        "games": games,
        "network_calls": calls,
        "native_batches": batches,
        "integer_sums": sums,
        "cells": cells,
        "timing_ns": times,
        "summary_ns": {
            k: {name: v for name, v in timing(t).items() if name != "samples_ns"}
            for k, t in times.items()
        },
        "coverage": "partial" if batches else "unchanged",
    }


def check_sources():
    pins = json.loads((ROOT / PP / "SHA256SUMS.json").read_bytes())
    for name in (
        "compact.quick",
        "compact.nine",
        "compact.policy",
        "compact.standalone",
        "challenge.student",
        "pp45.engine",
        "pp45.player",
        "pp45.belief",
        "gpu.sample_fast",
        "v10.policy",
        "v10.player",
        "v10.features",
        "v10.native",
    ):
        path = name.replace(".", "/") + ".py"
        file = ROOT / PP / path
        require(
            Path(sys.modules[name].__file__).resolve() == file
            and compact.digest(file) == pins[path],
            "application source drift",
        )
    for path in ("v10/native.cpp", "v10/features.cpp", "v10/features.hpp"):
        require(compact.digest(ROOT / PP / path) == pins[path], "V10 source drift")


def worker(case, library, assets=None):
    # Only the evaluation checkout participates in module resolution.
    with patch.object(sys, "path", [str(ROOT / PP), *sys.path]):
        from chalkstub.cpu import NativeCPU
        from compact import nine, quick, standalone
        from compact import policy as base
        from v10 import features, native, player, policy

    check_sources()
    for image in (
        QUICK,
        compact.PLAYER,
        ROOT / PP / "v10/cache",
        ROOT / PP / "gpu/cache/sample_fast.so",
    ):
        require(image.resolve() == image, "indirect native image")
    library_id = compact.digest(library)
    cpu = Uniform(NativeCPU(library))
    version, name = case.split("/")
    with TemporaryDirectory(prefix="pp45-replay-") as tmp:
        folder = Path(tmp).resolve()
        hashes, sources = stage(inventory(), case, assets, folder)
        pp = folder / PP
        out = pp / "compact_data"
        quick_id = compact.digest(QUICK)
        with (
            patch.object(nine, "OUT", out),
            patch.object(base, "OUT", out),
            patch.object(standalone, "OUT", out),
            patch.object(player, "ROOT", pp),
            patch.object(policy, "ROOT", pp),
        ):
            if version == "v9":
                module = quick
                actor = policy.make({"model": "V9", "mode": name})
                model = quick.network(compact.MODEL)
                roller = None if name == "pure" else quick.fast()
                libraries = {"player": compact.PLAYER}
            else:
                module = policy
                # V10 makes a private native image from ROOT. Supply the local build only.
                local = pp / "compact/cache/quick.so"
                local.parent.mkdir(parents=True)
                copyfile(QUICK, local)
                require(compact.digest(local) == quick_id, "wrong continuation image")
                bound = getclosurevars(player.load(name)).nonlocals
                model, roller = bound["net"], bound["roller"]
                libraries = {
                    "native": model.library_path,
                    "features": Path(features._lib()._name),
                    "sampler": ROOT / PP / "gpu/cache/sample_fast.so",
                }

                def actor(view):
                    return player.choose(view, name)

            def validate_loaded():
                if version == "v9":
                    compact.check_model(model)
                else:
                    path = PP + f"v10_data/round2/{name}/weights.npz"
                    require(
                        type(model) is native.Native
                        and model.path == folder / path
                        and model.name == name[0]
                        and model.sha256 == hashes[path],
                        "wrong loaded V10 model",
                    )
                if roller is not None:
                    require(
                        type(roller) is nine.Continuation
                        and sha256(bytes(roller.params)).hexdigest() == hashes[SMALL],
                        "wrong loaded continuation",
                    )
                require(compact.digest(QUICK) == quick_id, "continuation image drift")
                return {k: compact.digest(p) for k, p in libraries.items()}

            images = validate_loaded()
            report = compare(case, actor, module, model, roller, cpu)
            require(
                validate_loaded() == images and compact.digest(library) == library_id,
                "library drift",
            )
            for path, digest in hashes.items():
                require(
                    compact.digest(sources[path]) == compact.digest(folder / path) == digest,
                    "model drift",
                )
    return dict(
        report,
        assets=hashes,
        library_sha256=library_id,
        quick_sha256=quick_id,
        images_sha256=images,
    )


def evaluate(library, assets=None):
    start = perf_counter_ns()
    hashes = compact.digest(library), compact.digest(QUICK)
    players = []
    for case in CASES:
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "benchmarks.backend.continuation",
            "--library",
            str(library),
            "--case",
            case,
        ]
        if assets is not None:
            cmd.extend(("--assets", str(assets)))
        remaining = BUDGET_NS - (perf_counter_ns() - start)
        require(remaining > 0, "replay deadline")
        trial = json.loads(subprocess.check_output(cmd, timeout=remaining / 1e9))
        require(
            trial["player"] == "pp45/" + case
            and (trial["library_sha256"], trial["quick_sha256"]) == hashes,
            "worker identity mismatch",
        )
        players.append(trial)
    require(hashes == (compact.digest(library), compact.digest(QUICK)), "library drift")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "replay deadline")
    return {
        "schema": "playlemma.pp45-continuation/v1",
        "equivalence": "pass",
        "library_sha256": hashes[0],
        "quick_sha256": hashes[1],
        "players": players,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "elapsed_ns": elapsed,
        "scope": "Only equal-weight continuation sums. Paired steps include observers and shared "
        "warm caches. Diagnostic only, no speed or playing strength inference.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument(
        "--assets", type=Path, help="Optional read-only root for absent pinned data"
    )
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        if args.case:
            signal.alarm(BUDGET_NS // 1_000_000_000)
            report = worker(args.case, args.library, args.assets)
        else:
            report = evaluate(args.library, args.assets)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        # Neither file names nor the worker command line belong in a public report.
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
