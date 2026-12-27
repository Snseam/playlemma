"""Offline DDZ54 self-play. Supply Chalkstub on PYTHONPATH, never the asset tree.

python -B -m benchmarks.backend.hd_choice --assets ../playlemma --library "$CPU_LIB"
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
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend import external_audit as audit
from benchmarks.backend import inventory
from benchmarks.backend.choices import Chooser
from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.uniform import Uniform
from projects.doudizhu import rules

FIRST, COUNT = 92020001, 2
BUDGET_NS = 180_000_000_000
FP, HD = "FPDou", "HyperDou-Net v1.0"
FILES = {
    FP: tuple(audit.DD + f"references/{role}_weights.ckpt" for role in audit.ROLES),
    HD: (audit.DD + "hd-net.pt",),
}
ROWS = tuple(row for row in inventory.doudizhu() if set(row["external"]) & FILES.keys())
CASES = tuple(row["id"] for row in ROWS)


def stage(assets, cache):
    """Only the four loose, pinned checkpoints. No archive or runtime fallback."""
    groups, pins = audit.declarations()
    hashes, issues = {}, {}
    for model, paths in FILES.items():
        require(set(paths) == set(groups[model]["required"]), "changed declarations")
        for path in paths:
            try:
                with audit.regular_file(assets, path) as stream:
                    data = stream.read((80 << 20) + 1)
            except FileNotFoundError:
                issues[path] = "missing"
                continue
            except (ValueError, OSError):
                issues[path] = "unsafe_or_unreadable"
                continue
            digest = sha256(data).hexdigest()
            if not 0 < len(data) <= 80 << 20 or set(pins.get(path, {}).values()) != {digest}:
                issues[path] = "unverified"
                continue
            target = cache / Path(path).relative_to(audit.DD)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
            hashes[path] = digest
    return hashes, issues


@contextmanager
def isolated_weights(cache):
    from benchmarks.doudizhu import fpdou, hyper, open_weights

    with ExitStack() as stack:
        stack.enter_context(patch.object(open_weights, "CACHE", cache))
        for loader in (
            open_weights.checked,
            open_weights.bundle,
            fpdou.arrays,
            fpdou.weights,
            hyper.weights,
        ):
            loader.cache_clear()
            stack.callback(loader.cache_clear)
        yield


def factory(row):
    """Return a new bound decision function per seat. Preserve the bidder's own KV cache."""
    from benchmarks.doudizhu import fpdou, hyper, v7, v7_bid
    from benchmarks.doudizhu.v8 import ceiling, certified, guarded, play, policy
    from benchmarks.doudizhu.v8.v84 import search
    from benchmarks.doudizhu.v8.v85 import policy as v85
    from benchmarks.doudizhu.v8.v86 import policy as v86

    version, mode = row["version"], row["config"]
    if version == FP:
        require(mode in ("score", "winrate"), "unknown FPDou objective")
        entry = fpdou.choose
    else:
        fixed, auction = {
            "HyperDou": (hyper.Actor, v7_bid.BidActor),
            "v7": (v7.Policy, v7_bid.BidPolicy),
            "v8": (policy.Policy, None),
            "v8.1": (guarded.Policy, play.AuctionPolicy),
            "v8.2": (ceiling.Policy, ceiling.AuctionPolicy),
            "v8.3": (certified.Policy, certified.AuctionPolicy),
            "v8.4": (search.Policy, search.AuctionPolicy),
            "v8.5": (None, v85.AuctionPolicy),
            "v8.6": (None, v86.AuctionPolicy),
        }[version]
        entry = {"fixed": fixed, "bid123": auction}[mode]
        require(entry is not None, "unsupported contract")
    name = entry.__module__.replace(".", "/") + ".py:" + entry.__name__
    require(name == row["entrypoint"], "different policy entry")
    if version == FP:
        return lambda: partial(entry, objective=mode)
    return lambda: entry().choose


class Probe:
    """Record the ordered raw scores on both paths. Replace only real multi-way choices."""

    def __init__(self, backend=None):
        self.chooser = Chooser(backend) if backend is not None else None
        self.events = []
        self.native_ns = []
        self.sites = Counter()
        self.inference = Counter()
        self.last_logits = None

    def pick(self, site, ids, values, original):
        scores = [float(x) for x in values]  # Exact widening of NumPy float32.
        require(len(ids) == len(scores) > 0 and all(map(math.isfinite, scores)), "bad scores")
        index = int(original)
        if self.chooser is not None and len(scores) > 1:
            start = perf_counter_ns()
            index = self.chooser.pick(scores)
            self.native_ns.append(perf_counter_ns() - start)
            require(index == original, "original argmax changed")
            self.sites[site] += 1
        self.events.append((site, tuple(ids), bits(scores), index))
        return index

    def token(self, choices, *, key):
        original = max(choices, key=key)
        # Actor.choose also evaluates the unrestricted list with the same logits
        # to set 'overridden'. That comparison cannot choose an action.
        if key.__self__ is self.last_logits:
            return original
        self.last_logits = key.__self__
        self.inference["play_tokens"] += 1
        require(choices == sorted(set(choices)), "unexpected token order")
        index = self.pick("token", choices, map(key, choices), choices.index(original))
        return choices[index]

    @contextmanager
    def observe(self):
        import numpy as np

        from benchmarks.doudizhu import fpdou, hyper, v7_bid

        probe = self
        original_logits = fpdou.logits

        def logits(role, x):
            probe.inference["fpdou_" + role] += 1
            return original_logits(role, x)

        def bid(values):
            probe.inference["bid_tokens"] += 1
            return probe.pick("bid", range(len(values)), values, np.argmax(values))

        class Objective(np.ndarray):
            # FPDou uses ndarray.argmax, not np.argmax. A view of the exp result
            # inherits the original in-place normalization, matmul and row sum.
            def argmax(self):
                require(self.ndim == 1, "unexpected objective shape")
                return probe.pick("objective", range(len(self)), self, super().argmax())

        # Module-local facades leave global NumPy and the V8 advisor untouched.
        fp_np, bid_np = SimpleNamespace(**vars(np)), SimpleNamespace(**vars(np))
        fp_np.exp = lambda x: np.exp(x).view(Objective)
        bid_np.argmax = bid
        with (
            patch.object(fpdou, "np", fp_np),
            patch.object(fpdou, "logits", logits),
            patch.object(v7_bid, "np", bid_np),
            patch.object(hyper, "max", self.token, create=True),
        ):
            yield


def play_game(seed, fixed, new_seat, probe, deadline):
    state = rules.deal(seed)
    seats = [new_seat() for _ in range(3)]
    steps, times = [], []
    while state.turn is not None:
        start = perf_counter_ns()
        require(start < deadline, "replay budget exceeded")
        before = len(probe.events)
        if fixed and state.landlord is None:
            index = int(state.turn == seed % 3)
        else:
            index = seats[state.turn](state.actor())
        state = state.step(index)  # The referee also rejects non-int and illegal indices.
        times.append(perf_counter_ns() - start)
        steps.append((index, state, probe.events[before:]))
    if fixed:
        require(state.landlord == seed % 3 and state.bid == 1, "changed fixed contract")
    return steps, rules.settle(state), times


def verify(seed, original, candidate):
    steps, settlement, _ = original
    require(steps == candidate[0], "action, successor or ordered score mismatch")
    require(settlement == candidate[1] and sum(settlement["scores"]) == 0, "settlement mismatch")
    final = steps[-1][1]
    trace = sha256()
    for step in steps:
        trace.update(repr(step).encode())
    trace.update(repr(settlement).encode())
    return {
        "seed": seed,
        "steps": len(steps),
        "bids": [[seat, move.rank] for seat, move in final.history if move.kind == "bid"],
        "landlord": final.landlord,
        "bid": final.bid,
        "scores": settlement["scores"],
        "trace_sha256": trace.hexdigest(),
    }


def compare(row, cpu, hashes, deadline):
    new_seat = factory(row)
    fixed = row["config"] != "bid123"
    times = {"original": [], "candidate": []}
    games, native_ns = [], []
    sites, inference = Counter(), Counter()
    for offset in range(COUNT):
        seed = FIRST + offset
        probes = {"original": Probe(), "candidate": Probe(cpu)}
        results = {}
        for side in times if offset == 0 else reversed(times):
            with probes[side].observe():
                results[side] = play_game(seed, fixed, new_seat, probes[side], deadline)
            times[side].extend(results[side][2])
        game = verify(seed, results["original"], results["candidate"])
        probe = probes["candidate"]
        require(probes["original"].inference == probe.inference, "model call mismatch")
        counts = [len(ids) for _, ids, _, _ in probes["original"].events if len(ids) > 1]
        require(
            probe.chooser.calls == len(counts) == len(probe.native_ns)
            and probe.chooser.cells == sum(counts),
            "choice coverage mismatch",
        )
        game.update(
            native_calls=probe.chooser.calls,
            keys=probe.chooser.cells,
            ties=probe.chooser.ties,
            model_calls=dict(probe.inference),
        )
        games.append(game)
        native_ns.extend(probe.native_ns)
        sites.update(probe.sites)
        inference.update(probe.inference)
    return {
        "id": row["id"],
        "entrypoint": row["entrypoint"],
        "contract": "fixed" if fixed else "bid123",
        "games": games,
        "assets": {path: hashes[path] for dep in row["external"] for path in FILES[dep]},
        "timing_ns": times,
        "native_ns": native_ns,
        "native_calls": len(native_ns),
        "sites": sites,
        "model_calls": inference,
        "keys": sum(game["keys"] for game in games),
        "ties": sum(game["ties"] for game in games),
        "scope": "order_only",
        "coverage": "partial" if native_ns else "unchanged",
        "decision": "retain_original",
    }


def run(assets, library):
    start = perf_counter_ns()
    root = assets.resolve()
    require(not any(Path(p).resolve().is_relative_to(root) for p in sys.path), "asset import path")
    require(not library.resolve(strict=True).is_relative_to(root), "asset library")
    require(not Path(gettempdir()).resolve().is_relative_to(root), "unsafe temporary root")
    require(len(CASES) == len(set(CASES)) == 17, "unexpected registry")
    import numpy as np
    from chalkstub.cpu import NativeCPU

    pin = sha256(library.read_bytes()).hexdigest()
    cpu = Uniform(NativeCPU(library))
    trials, gaps = [], []
    with TemporaryDirectory() as tmp:
        cache = Path(tmp)
        hashes, issues = stage(assets, cache)
        with isolated_weights(cache):
            for row in ROWS:
                paths = [p for dep in row["external"] for p in FILES[dep]]
                missing = {p: issues[p] for p in paths if p in issues}
                if missing:
                    gaps.append({"id": row["id"], "issues": missing})
                    continue
                trials.append(compare(row, cpu, hashes, start + BUDGET_NS))
    require(pin == sha256(library.read_bytes()).hexdigest(), "library drift")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "replay budget exceeded")
    return {
        "schema": "playlemma.hd-choice/v1",
        "scope": "DDZ54 self-play. Only objective, bid and legal token argmax. Original "
        "networks, advice and search. Timings include observers and shared caches.",
        "equivalence": "incomplete" if gaps else "pass",
        "library_sha256": pin,
        "elapsed_ns": elapsed,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "trials": trials,
        "gaps": gaps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    signal.alarm(BUDGET_NS // 1_000_000_000)
    report = run(args.assets, args.library)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if report["gaps"]:
        raise SystemExit(1)
