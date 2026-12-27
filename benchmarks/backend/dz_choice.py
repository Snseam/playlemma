"""Offline DDZ54 action ordering. Only the real policies produce scores and shortlists.

PYTHONPATH=../Chalkstub python -B -s -m benchmarks.backend.dz_choice \
    --assets ../playlemma --library ../Chalkstub/build/libchalkstub_cpu.dylib
"""

import argparse
import json
import math
import os
import platform
import signal
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from adapters import doudizhu as api
from benchmarks.backend import external_audit as audit
from benchmarks.backend import inventory
from benchmarks.backend.choices import Chooser
from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.uniform import Uniform

FIRST, COUNT = 92019001, 2
BUDGET_NS = 180_000_000_000
WP, ADP, RES, V5, V6, EQUILIBRIUM = CASES = (
    "doudizhu/DouZero/WP",
    "doudizhu/DouZero/ADP",
    "doudizhu/DouZero/ResNet",
    "doudizhu/v5/ensemble",
    "doudizhu/v6/rerank",
    "doudizhu/v6/equilibrium",
)


def stage(assets, directory):
    """Copy only the nine authenticated byte strings. Never reopen a source by name."""
    groups, pins = audit.declarations()
    verified, issues = {}, {}
    for variant, prefix in (("WP", "WP"), ("ADP", "ADP"), ("ResNet", "Res")):
        group = "DouZero " + variant
        names = [audit.DD + f"{prefix}-{role}.ckpt" for role in audit.ROLES]
        require(groups[group]["required"] == names, "unexpected checkpoint list")
        for path in names:
            try:
                with audit.regular_file(assets, path) as source:
                    data = source.read((16 << 20) + 1)
            except FileNotFoundError:
                issues[path] = "missing"
                continue
            except TimeoutError:
                raise
            except (ValueError, OSError):
                issues[path] = "unsafe_or_unreadable"
                continue
            digest = sha256(data).hexdigest()
            if not 0 < len(data) <= 16 << 20 or set(pins.get(path, {}).values()) != {digest}:
                issues[path] = "unverified"
                continue
            with (directory / Path(path).name).open("xb") as output:
                output.write(data)
            verified[path] = digest
    return groups, verified, issues


@contextmanager
def models(directory):
    from benchmarks.doudizhu import douzero, residual, weights

    # championship normally prepends an optional runtime directory. Disable its
    # importer before the module runs and discard its path edits after import.
    runtime = str(inventory.ROOT / audit.DD / "runtime")
    with (
        patch.object(sys, "path", sys.path.copy()),
        patch.dict(sys.path_importer_cache, {runtime: None}),
    ):
        from benchmarks.doudizhu import championship

    with ExitStack() as stack:
        for module in (weights, residual):
            stack.enter_context(patch.object(module, "CACHE", directory))
        for load in (douzero.load, residual.load):
            load.cache_clear()
            stack.callback(load.cache_clear)
        yield championship.rival


def policy(row, rival):
    from benchmarks.doudizhu import douzero, play, rerank
    from engines.doudizhu import ensemble

    case = row["id"]
    function, args = {
        WP: (douzero.choose, {"group": "WP"}),
        ADP: (douzero.choose, {"group": "ADP"}),
        RES: (rival, {"name": "ResNet"}),
        V5: (ensemble.choose, {"networks": douzero}),
        V6: (rerank.choose, {}),
        EQUILIBRIUM: (play.game, {"seat": 0, "auto": True, "equilibrium": True}),
    }[case]
    name = function.__module__.replace(".", "/") + ".py:" + function.__name__
    require(name == row["entrypoint"], "policy entrypoint changed")
    return partial(function, **args)


class Replay:
    """One independent playthrough. Record each scored action in its original order."""

    def __init__(self, deadline, chooser=None):
        self.deadline = deadline
        self.chooser = chooser
        self.steps = []
        self.times = []
        self.native_ns = []
        self.settlement = None
        self.model_calls = Counter()
        self.plan_checks = self.plan_actions = 0
        self.plan_observations = 0
        self.calls = self.keys = 0

    def turn(self, state):
        actor = api.turn(state)
        if actor is not None:
            self.start = perf_counter_ns()
            require(self.start < self.deadline and len(self.steps) < 165, "DDZ replay limit")
            self.indices = None
            self.choice = None
            self.networks = []
            self.plan_action = None
        return actor

    def pick(self, indices, scores, original):
        labels = tuple(indices)
        values = [float(x) for x in scores]
        require(
            self.choice is None
            and len(labels) == len(set(labels)) == len(values) > 1
            and all(map(math.isfinite, values)),
            "invalid or duplicate selection",
        )
        if self.chooser is None:
            index = original()
        else:
            start = perf_counter_ns()
            index = self.chooser.pick(values)
            self.native_ns.append(perf_counter_ns() - start)
        require(index == values.index(max(values)), "wrong first maximum")
        self.choice = (labels, bits(values), labels[index])
        self.calls += 1
        self.keys += len(labels)
        return index

    def maximum(self, allowed, *, key):
        # Only ensemble.choose's final max. Preserve certificate order and exclusions.
        labels = tuple(allowed)
        pos = self.pick(labels, map(key, labels), lambda: labels.index(max(labels, key=key)))
        return labels[pos]

    def play(self, state, index):
        after = api.play(state, index)
        self.times.append(perf_counter_ns() - self.start)
        require(bool(self.networks) == (self.choice is not None), "unobserved inference")
        if self.choice is not None:
            labels, _, selected = self.choice
            require(
                index == selected and all(0 <= i < len(state.actions()) for i in labels),
                "shortlist or selected action changed",
            )
        if self.plan_action is not None:
            require(self.choice is None and self.plan_action == index, "plan overridden")
            self.plan_actions += 1
        self.steps.append((index, after, self.choice, self.networks, self.plan_action))
        return after

    def result(self, state):
        self.settlement = api.result(state)
        require(sum(self.settlement["scores"]) == 0, "invalid settlement")
        return self.settlement

    @contextmanager
    def observe(self, case):
        import numpy as np

        from benchmarks.doudizhu import douzero, residual
        from engines.doudizhu import ensemble

        record = self
        forward, res_forward, observation = douzero.forward, residual.forward, residual.observation

        class Scores(np.ndarray):
            # V6 applies its original NumPy arithmetic to the residual array.
            # Intercept argmax on the resulting mix, never the WP shortlist sort.
            def argmax(self, axis=None, out=None):
                require(axis is None and out is None and self.ndim == 1, "unexpected argmax")
                labels = range(len(self)) if record.indices is None else record.indices
                return record.pick(labels, self, lambda: int(np.asarray(self).argmax()))

        def log(group, role, values):
            require(
                values.ndim == 1
                and values.dtype in (np.float32, np.float64)
                and np.isfinite(values).all(),
                "invalid network output",
            )
            self.networks.append((group, role, values.dtype.str, values.tobytes()))
            self.model_calls[group] += 1

        def recurrent(group, role, z, x):
            values = forward(group, role, z, x)
            log(group, role, values)
            return values.view(Scores) if case in (WP, ADP) else values

        def shortlist(view, selected):
            self.indices = tuple(selected)
            return observation(view, selected)

        def residual_scores(role, z, meta):
            values = res_forward(role, z, meta)
            log("ResNet", role, values)
            require(self.indices is not None, "missing residual indices")
            return values.view(Scores)

        with (
            patch.object(douzero, "forward", recurrent),
            patch.object(residual, "observation", shortlist),
            patch.object(residual, "forward", residual_scores),
            patch.object(ensemble, "max", self.maximum, create=True),
        ):
            yield

    def equilibrium(self, seed, game, ticket_seed=None):
        from benchmarks.doudizhu import play
        from research.doudizhu import strategy

        record = self

        class Plan(strategy.Continuation):
            def observe(self, public):
                record.plan_observations += 1
                return super().observe(public)

            def choose(self, view):
                record.plan_checks += 1
                record.plan_action = super().choose(view)
                return record.plan_action

        # Leave all bids and all continuation decisions to play.game.
        with (
            patch.object(play, "Continuation", Plan),
            patch.object(play, "print", lambda *args: None, create=True),
            patch.object(play, "api", self),
        ):
            if ticket_seed is None:
                game(seed)
            else:
                # The same sequence of uniform tickets, independent of the deal.
                draw = partial(strategy.draw, random_below=Random(ticket_seed).randrange)
                with patch.object(strategy, "draw", draw):
                    game(seed)
        require(self.plan_checks == len(self.steps), "continuation was bypassed")

    new_game = staticmethod(api.new_game)
    view = staticmethod(api.view)
    actions = staticmethod(api.actions)

    def fixed(self, seed, choose):
        state = api.new_game(seed)
        while self.turn(state) is not None:
            index = int(state.turn == seed % 3) if state.landlord is None else choose(state.actor())
            state = self.play(state, index)
        require(state.bid == 1 and state.landlord == seed % 3, "wrong fixed contract")
        self.result(state)


def verify(seed, original, candidate):
    require(
        original.steps
        and original.steps == candidate.steps
        and original.settlement is not None
        and original.settlement == candidate.settlement
        and original.model_calls == candidate.model_calls
        and original.plan_observations == candidate.plan_observations
        and original.plan_checks == candidate.plan_checks,
        "action, successor, score or settlement mismatch",
    )
    require(
        len(candidate.native_ns) == candidate.chooser.calls == original.calls
        and candidate.chooser.cells == original.keys,
        "unexpected native coverage",
    )
    final = original.steps[-1][1]
    return {
        "seed": seed,
        "steps": len(original.steps),
        "landlord": final.landlord,
        "bid": final.bid,
        "bids": [move.rank for _, move in final.history if move.kind == "bid"],
        "scores": original.settlement["scores"],
        "trace_sha256": sha256(repr((original.steps, original.settlement)).encode()).hexdigest(),
        "calls": original.calls,
        "verified_scores": original.keys,
        "ties": candidate.chooser.ties,
        "model_calls": dict(original.model_calls),
        "plan_checks": original.plan_checks,
        "plan_observations": original.plan_observations,
        "plan_actions": original.plan_actions,
    }


def compare(row, assets, backend, rival, deadline, *, seeds=None, ticket_seed=None):
    case = row["id"]
    choose = policy(row, rival)
    times = {"original": [], "candidate": []}
    games, native_ns = [], []
    inference = Counter()
    for offset, seed in enumerate(range(FIRST, FIRST + COUNT) if seeds is None else seeds):
        paths = {"original": Replay(deadline), "candidate": Replay(deadline, Chooser(backend))}
        for side in paths if not offset else reversed(paths):
            record = paths[side]
            with record.observe(case):
                if case == EQUILIBRIUM:
                    record.equilibrium(seed, choose, ticket_seed)
                else:
                    record.fixed(seed, choose)
            times[side].extend(record.times)
        games.append(verify(seed, **paths))
        inference.update(paths["original"].model_calls)
        native_ns.extend(paths["candidate"].native_ns)
    calls = len(native_ns)
    return {
        "id": case,
        "assets": assets,
        "entrypoint": row["entrypoint"],
        "contract": "play.game" if case == EQUILIBRIUM else "fixed",
        "games": games,
        "native_calls": calls,
        "native_ns": native_ns,
        "model_calls": dict(inference),
        "keys": sum(g["verified_scores"] for g in games),
        "ties": sum(g["ties"] for g in games),
        "timing_ns": times,
        "coverage": "partial" if calls else "unchanged",
        "scope": "order_only",
        "decision": "retain_original",
    }


def run(assets, library):
    start = perf_counter_ns()
    root = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path)
        and not library.resolve(strict=True).is_relative_to(root),
        "assets must be data only",
    )
    import numpy as np
    from chalkstub.cpu import NativeCPU

    pin = sha256(library.read_bytes()).hexdigest()
    backend = Uniform(NativeCPU(library))
    rows = {row["id"]: row for row in inventory.doudizhu()}
    trials, gaps = [], []
    tmp_root = Path("/tmp").resolve(strict=True)
    require(not tmp_root.is_relative_to(root), "unsafe temporary directory")
    with TemporaryDirectory(dir=tmp_root) as tmp:
        groups, verified, issues = stage(assets, Path(tmp))
        with models(Path(tmp)) as rival:
            for case in CASES:
                row = rows[case]
                paths = [p for group in row["external"] for p in groups[group]["required"]]
                missing = {p: issues[p] for p in paths if p in issues}
                if missing:
                    gaps.append({"id": case, "issues": missing})
                    continue
                files = {p: verified[p] for p in paths}
                trials.append(compare(row, files, backend, rival, start + BUDGET_NS))
    require(sha256(library.read_bytes()).hexdigest() == pin, "library drift")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "batch time limit")
    return {
        "schema": "playlemma.dz-choice/v1",
        "equivalence": "incomplete" if gaps else "pass",
        "library_sha256": pin,
        "elapsed_ns": elapsed,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "scope": "One-world action order only. Shared caches and observers. No inference replacement.",
        "gaps": gaps,
        "trials": trials,
    }


def timeout(*_):
    raise TimeoutError("batch time limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(BUDGET_NS // 1_000_000_000)
    try:
        report = run(args.assets, args.library)
    finally:
        signal.alarm(0)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if report["gaps"]:
        raise SystemExit(1)
