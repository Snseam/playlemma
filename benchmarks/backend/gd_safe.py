"""Cold-process GD108 DanZero safe replay. Single-owner offline experiment only."""

import argparse
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch

from benchmarks.backend import danzero as dz
from benchmarks.backend import gd_trial
from benchmarks.backend.danzero_trial import TIMEOUT, peak, positive, verify_times
from benchmarks.backend.doudizhu import require, timing
from benchmarks.backend.gd_rows import Adapter, PackedMoves
from projects.guandan import cards, game
from research.guandan import guard

FIRST = (92027001, 92028001)
DEALS = 16
SIDES = ("original", "rows")
SCHEMA = "playlemma.gd-safe/v1"
# Untouched 88400f8, including proposals, corrections and every successor.
FROZEN = "29e54f3298bc31d8d9814d530ef0cb7ba448d513cca79462db1774af8ab3f13c"


class SafeRows:
    """Keep the original solver's root equality check and recursive move generation."""

    def __init__(self, base):
        self.base = base
        self.restored = 0

    def __call__(self, obs):
        proposal = self.base(obs)
        if not guard.applicable(obs):
            return guard.correct(obs, proposal)
        if isinstance(obs.moves, PackedMoves):
            obs = replace(obs, moves=tuple(obs.moves))
            self.restored += 1
        with patch.object(game, "legal", cards.legal):
            return guard.correct(obs, proposal)


def sources():
    return {
        **gd_trial.sources(),
        **{
            k: sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
            for k in ("gd_safe.py", "danzero.py", "danzero_trial.py")
        },
    }


def deals(first):
    for i in range(DEALS):
        yield first + i, 2 + i % 13


def review(model, adapter):
    reference, candidate = dz.Player(model, True), dz.Player(model, False)
    base = candidate.actor
    candidate.actor = SafeRows(base)
    games = []
    for first in FIRST:
        for seed, level in deals(first):
            state = dz.deal(seed, level)
            trace, moves, features, scores = sha256(), sha256(), sha256(), sha256()
            sizes, events = [], []
            while state.turn is not None:
                require(len(sizes) < 440, "step limit")
                obs = state.observe()
                n = len(obs.moves)
                x = model.features(obs)
                expected = reference.step(state)
                raw, proposal, chosen, after = expected
                if reference.guard_eligible:
                    events.append([len(sizes), proposal, chosen])
                else:
                    require(proposal == chosen, "correction outside duel")
                sizes.append(n)
                trace.update(repr((n, proposal, chosen, after)).encode())
                moves.update(repr(obs.moves).encode())
                features.update(x.tobytes())
                if raw is not None:
                    scores.update(raw)
                with adapter.install(base, write_rows=True):
                    alt = state.observe()
                    require(
                        replace(alt, moves=tuple(alt.moves)) == obs
                        and guard.applicable(alt) == reference.guard_eligible,
                        "declarations or guard scope",
                    )
                    y = base.features(alt)
                    require(
                        y.shape == x.shape == (n, 567)
                        and y.dtype.str == x.dtype.str == "<f4"
                        and x.tobytes() == y.tobytes(),
                        "feature bits",
                    )
                    require(
                        candidate.step(state) == expected, "scores, proposal, decision or state"
                    )
                    require(
                        game.legal is adapter.legal and not adapter.fallbacks, "adapter drift"
                    )
                require(game.legal is cards.legal, "referee not restored")
                state = after
            games.append(
                {
                    "seed": seed,
                    "level": level,
                    "sizes": sizes,
                    "guard": events,
                    "trace_sha256": trace.hexdigest(),
                    "moves_sha256": moves.hexdigest(),
                    "features_sha256": features.hexdigest(),
                    "q_sha256": scores.hexdigest(),
                    "scores": list(state.scores),
                    "order": list(state.order),
                }
            )
    sizes = [n for g in games for n in g["sizes"]]
    require(
        adapter.move_calls == len(sizes)
        and adapter.row_calls == len(sizes) + sum(n > 1 for n in sizes)
        and candidate.actor.restored == sum(len(g["guard"]) for g in games),
        "incomplete native review",
    )
    return games


def measure(actor, adapter, first):
    traces, samples, guards = [], [], []
    for seed, level in deals(first):
        state = dz.deal(seed, level)
        trace, events, step = sha256(), [], 0
        while state.turn is not None:
            require(step < 440, "step limit")
            start = clock()
            obs = state.observe()
            chosen = actor(obs)
            state = state.play(chosen)
            samples.append(clock() - start)
            proposal = actor.base.proposal
            if guard.applicable(obs):
                events.append([step, proposal, chosen])
            trace.update(repr((len(obs.moves), proposal, chosen, state)).encode())
            step += 1
        traces.append(trace.hexdigest())
        guards.append(events)
    return {
        "first": first,
        "traces": traces,
        "guard": guards,
        "timing": timing(samples),
        "restored": actor.restored if adapter else 0,
        "move_calls": adapter.move_calls if adapter else 0,
        "row_calls": adapter.row_calls if adapter else 0,
        "fallbacks": adapter.fallbacks if adapter else 0,
    }


class Proposal:
    """Identical proposal capture in both timed paths. No extra network evaluation."""

    def __init__(self, model):
        self.model = model

    def __call__(self, obs):
        self.proposal = self.model(obs)
        return self.proposal


def worker(assets, library, side, first):
    start = clock()
    root = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path)
        and not library.resolve(strict=True).is_relative_to(root),
        "asset tree must remain data only",
    )
    import numpy as np

    with ExitStack() as stack:
        init = clock()
        model, pins = dz.load(assets)
        pin = adapter = None
        if side != "original":
            pin = sha256(library.read_bytes()).hexdigest()
            adapter = Adapter(library)
            require(adapter.rows is not None, "adapter unavailable")
        if side == "audit":
            data = {"games": review(model, adapter), "sources": sources()}
        else:
            base = Proposal(model)
            if adapter:
                stack.enter_context(adapter.install(model, write_rows=True))
                actor = SafeRows(base)
            else:
                actor = guard.Guard(base)
            setup = clock() - init
            data = dict(setup_ns=setup, **measure(actor, adapter, first))
        if adapter:
            require(pin == sha256(library.read_bytes()).hexdigest(), "library drift")
    return dict(
        side=side,
        model_sha256=pins[dz.ASSET],
        library_sha256=pin,
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        peak_rss_bytes=peak(),
        elapsed_ns=clock() - start,
        **data,
    )


def plan(attempt):
    require(type(attempt) is int and attempt in (1, 2), "unknown attempt")
    a, b = FIRST if attempt == 1 else FIRST[::-1]
    return ((a, SIDES), (b, SIDES[::-1]))


def verify_review(audit):
    gd_trial.verify_worker(audit, "audit", audit["library_sha256"])
    require(audit["sources"] == sources(), "source mismatch")
    raw = json.dumps(audit["games"], sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == FROZEN, "control game mismatch")


def passes(base, rows):
    return 10 * rows[0] <= 9 * base[0] and 10 * rows[1] <= 11 * base[1]


def summarize(attempt, audit, blocks, wall_ns):
    verify_review(audit)
    elapsed = audit["elapsed_ns"]
    gates = []
    for (first, sides), block in zip(plan(attempt), blocks, strict=True):
        offset = FIRST.index(first) * DEALS
        games = audit["games"][offset : offset + DEALS]
        sizes = [n for g in games for n in g["sizes"]]
        events = [g["guard"] for g in games]
        count = sum(map(len, events))
        require(count > 0, "missing guard coverage")
        costs = {}
        for side, row in zip(sides, block, strict=True):
            common = {k: v for k, v in row.items() if k not in ("guard", "restored")}
            gd_trial.verify_worker(common, side, audit["library_sha256"])
            require(
                positive(row["first"])
                and row["first"] == first
                and row["traces"] == [g["trace_sha256"] for g in games]
                and json.dumps(row["guard"]) == json.dumps(events),
                "different deal, successor or guard event",
            )
            counts = (row["move_calls"], row["row_calls"], row["restored"], row["fallbacks"])
            expected = (len(sizes), sum(n > 1 for n in sizes), count, 0)
            require(
                all(type(n) is int for n in counts)
                and counts == (expected if side == "rows" else (0, 0, 0, 0)),
                "missing execution or fallback",
            )
            t = row["timing"]
            verify_times(t, len(sizes))
            require(all(positive(v) for k, v in t.items() if k != "samples_ns"), "timing")
            total = row["setup_ns"] + t["total_ns"]
            require(positive(row["setup_ns"]) and total <= row["elapsed_ns"], "setup")
            costs[side] = (total, t["p99_ns"])
            elapsed += row["elapsed_ns"]
        gates.append(passes(costs["original"], costs["rows"]))
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "total budget")
    return {
        "schema": SCHEMA,
        "id": dz.CASES[1],
        "attempt": attempt,
        "verdict": "pass",
        "wall_ns": wall_ns,
        "audit": audit,
        "blocks": blocks,
        "decision": "local_trial" if all(gates) else "retain_original",
    }


def joint(reports):
    for attempt, report in zip((1, 2), reports, strict=True):
        require(
            positive(report["attempt"])
            and report
            == summarize(attempt, report["audit"], report["blocks"], report["wall_ns"]),
            "invalid report",
        )
    require(
        reports[0]["audit"]["library_sha256"] == reports[1]["audit"]["library_sha256"],
        "different libraries",
    )
    return (
        "local_trial"
        if all(r["decision"] == "local_trial" for r in reports)
        else "retain_original"
    )


def run(assets, library, attempt):
    order = plan(attempt)
    start = clock()

    def process(side, first):
        remaining = TIMEOUT - (clock() - start) / 1e9
        require(remaining > 0, "shared trial deadline")
        cmd = [
            sys.executable,
            "-B",
            "-s",
            "-m",
            "benchmarks.backend.gd_safe",
            "--assets",
            str(assets),
            "--library",
            str(library),
            "--worker",
            side,
            "--first",
            str(first),
        ]
        return json.loads(
            subprocess.check_output(cmd, timeout=remaining, stderr=subprocess.PIPE)
        )

    audit = process("audit", FIRST[0])
    verify_review(audit)
    blocks = [[process(side, first) for side in sides] for first, sides in order]
    return summarize(attempt, audit, blocks, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--attempt", type=int, choices=(1, 2))
    action.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--first", type=int, choices=FIRST)
    args = parser.parse_args()
    if bool(args.worker) != bool(args.first):
        parser.error("--first is for workers only")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        output = (
            worker(args.assets, args.library, args.worker, args.first)
            if args.worker
            else run(args.assets, args.library, args.attempt)
        )
        print(json.dumps(output, sort_keys=True, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - no local paths from child failures
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
