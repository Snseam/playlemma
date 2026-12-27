"""Offline GD108 DanZero float32 replay. No candidate import for archive checks."""

import argparse
import json
import os
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from benchmarks.backend import danzero as dz
from benchmarks.backend.doudizhu import require, timing

SEEDS = (92023001, 92024001)
DEALS = 8
MAX_ROWS = 4096
SIDES = ("original", "candidate")
STAGES = ("observe", "features", "network", "argmax", "play")
PIN = dz.external.FILES[dz.CHECKPOINT][1]
LIMIT = 512 * 1024**2
TIMEOUT = 180
SCHEMA = "playlemma.danzero-trial/v1"


def workspace(model):
    from chalkstub.dense_f32 import TanhWorkspace

    return TanhWorkspace(model.layers, max_rows=MAX_ROWS)


def backend_hash():
    from chalkstub import dense_f32

    return sha256(Path(dense_f32.__file__).read_bytes()).hexdigest()


def peak():
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else 1024 * value


def reference(model, rows):
    for w, b in model.layers[:-1]:
        rows = model.np.tanh(rows @ w + b)
        yield rows
    w, b = model.layers[-1]
    yield rows @ w + b


def split_probe(model, rows, expected, seed, step):
    """Stop at the first different activation. No timing for this rewrite."""
    np = model.np
    w, b = model.layers[0]
    require((rows[:, :513] == rows[:1, :513]).all(), "shared columns differ")
    y = np.tanh((rows[:1, :513] @ w[:513] + rows[:, 513:] @ w[513:]) + b)
    mask = y.view("u4") != expected.view("u4")
    if mask.any():
        i, j = map(int, np.unravel_index(mask.argmax(), mask.shape))
        return {
            "seed": seed,
            "step": step,
            "rows": len(rows),
            "row": i,
            "unit": j,
            "original_hex": expected[i, j].tobytes().hex(),
            "split_hex": y[i, j].tobytes().hex(),
            "changed": int(mask.sum()),
        }


def profile(model):
    # Separate run, with the original layer expressions. Reproduce the previous
    # score+action+successor digest, including the forced-move shortcut.
    ns = {k: [] for k in STAGES}
    games = []
    for offset in range(dz.COUNT):
        seed = dz.FIRST + offset
        state = dz.deal(seed, offset + 2)
        trace = sha256()
        steps = calls = scores = 0
        while state.turn is not None:
            require(steps < 440, "profile move limit")
            start = clock()
            obs = state.observe()
            end = clock()
            ns["observe"].append(end - start)
            raw, index = None, 0
            if len(obs.moves) > 1:
                start = clock()
                rows = model.features(obs)
                middle = clock()
                for w, b in model.layers[:-1]:
                    rows = model.np.tanh(rows @ w + b)
                w, b = model.layers[-1]
                q = rows @ w + b
                ranked = clock()
                index = int(q.argmax())
                end = clock()
                ns["features"].append(middle - start)
                ns["network"].append(ranked - middle)
                ns["argmax"].append(end - ranked)
                raw = q.tobytes()
                calls += 1
                scores += len(q)
            start = clock()
            state = state.play(index)
            ns["play"].append(clock() - start)
            trace.update(repr((raw, index, index, state)).encode())
            steps += 1
        games.append(
            {
                "seed": seed,
                "level": offset + 2,
                "steps": steps,
                "calls": calls,
                "verified_scores": scores,
                "trace_sha256": trace.hexdigest(),
                "scores": list(state.scores),
                "order": list(state.order),
            }
        )
    return {"games": games, "stages": {k: timing(v) for k, v in ns.items()}}


def check_layers(expected, actual, rows):
    for width, a, b in zip((512, 512, 512, 512, 512, 1), expected, actual, strict=True):
        require(
            a.shape == b.shape == (rows, width)
            and a.dtype.str == b.dtype.str == "<f4"
            and a.tobytes() == b.tobytes(),
            "layer bit mismatch",
        )


def replay(model, first, count, *, audit=False, side=None, candidate=None):
    instrumented = dz.Player(model, False) if audit else None
    games, samples = [], []
    mismatch = None
    for i in range(count):
        seed, level = first + i, i + 2
        state = dz.deal(seed, level)
        trace, layers = sha256(), sha256()
        steps = calls = scores = 0
        while state.turn is not None:
            require(steps < 440, "move limit")
            start = clock()
            obs = state.observe()
            n = len(obs.moves)
            if audit:
                index = model(obs)
                raw, _, captured, after = instrumented.step(state)
                require(index == captured, "instrumentation changed the original action")
                if n > 1:
                    x = model.features(obs)
                    original = tuple(reference(model, x))
                    actual = candidate.predict(x, audit=True)
                    check_layers(original, actual, n)
                    # Audit mode and the exact path used in the timed worker must agree.
                    q = candidate.predict(x)
                    require(q.tobytes() == original[-1].tobytes() == raw, "timed score mismatch")
                    for layer in original:
                        layers.update(layer.tobytes())
                    if first == dz.FIRST and mismatch is None:
                        mismatch = split_probe(model, x, original[0], seed, steps)
                    choice = int(q.argmax())
                else:
                    choice = 0
                require(
                    index == choice and after == state.play(choice),
                    "action or successor mismatch",
                )
            elif side == "original":
                index = model(obs)
            else:
                index = 0 if n == 1 else int(candidate.predict(model.features(obs)).argmax())
            state = state.play(index)
            samples.append(clock() - start)
            trace.update(repr((steps, n, index, state)).encode())
            steps += 1
            if n > 1:
                calls += 1
                scores += n
        game = {
            "seed": seed,
            "level": level,
            "steps": steps,
            "calls": calls,
            "verified_scores": scores,
            "scores": list(state.scores),
            "order": list(state.order),
            "trace_sha256": trace.hexdigest(),
        }
        if audit:
            game["layers_sha256"] = layers.hexdigest()
        games.append(game)
    return games, samples, mismatch


def worker(assets, side, first):
    start = clock()
    root = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(root) for p in sys.path),
        "asset tree must not be on the import path",
    )
    identity = backend_hash() if side != "original" else None
    import numpy as np

    init = clock()
    model, hashes = dz.load(assets)
    candidate = workspace(model) if side != "original" else None
    setup = clock() - init
    data = {
        "side": side,
        "model_sha256": hashes[dz.ASSET],
        "backend_sha256": identity,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
    }
    if side == "audit":
        data["profile"] = profile(model)
        games, _, mismatch = replay(model, dz.FIRST, dz.COUNT, audit=True, candidate=candidate)
        data.update(
            review=games,
            split_counterexample=mismatch,
            blocks=[replay(model, s, DEALS, audit=True, candidate=candidate)[0] for s in SEEDS],
        )
    else:
        games, samples, _ = replay(model, first, DEALS, side=side, candidate=candidate)
        data.update(games=games, timing=timing(samples), setup_ns=setup)
    if identity:
        require(identity == backend_hash(), "backend drift")
    return dict(data, peak_rss_bytes=peak(), elapsed_ns=clock() - start)


def positive(v):
    return type(v) is int and v > 0


def digest(v, size=64):
    return type(v) is str and len(v) == size and set(v) <= set("0123456789abcdef")


def verify_times(stats, count):
    ns = stats["samples_ns"]
    require(
        len(ns) == count and all(map(positive, ns)) and timing(ns) == stats,
        "invalid timing or sample count",
    )


def verify_identity(row, side, audit):
    common = {
        "side",
        "model_sha256",
        "backend_sha256",
        "python",
        "numpy",
        "machine",
        "peak_rss_bytes",
        "elapsed_ns",
    }
    fields = (
        {"review", "profile", "blocks", "split_counterexample"}
        if side == "audit"
        else {"games", "timing", "setup_ns"}
    )
    require(set(row) == common | fields, "unexpected worker fields")
    require(
        row["side"] == side
        and row["model_sha256"] == PIN
        and row["backend_sha256"] == (None if side == "original" else audit["backend_sha256"])
        and all(row[k] == audit[k] and row[k] for k in ("machine", "numpy", "python"))
        and positive(row["elapsed_ns"])
        and row["elapsed_ns"] <= TIMEOUT * 10**9
        and positive(row["peak_rss_bytes"]),
        "worker identity or budget mismatch",
    )


def verify_audit(audit, previous):
    verify_identity(audit, "audit", audit)
    require(
        digest(audit["backend_sha256"]) and len(audit["blocks"]) == len(SEEDS),
        "missing backend or deal blocks",
    )
    for first, games, count in [
        (dz.FIRST, audit["review"], dz.COUNT),
        *((s, g, DEALS) for s, g in zip(SEEDS, audit["blocks"], strict=True)),
    ]:
        require(len(games) == count, "missing audit games")
        for i, game in enumerate(games):
            require(
                set(game)
                == {
                    "seed",
                    "level",
                    "steps",
                    "calls",
                    "verified_scores",
                    "scores",
                    "order",
                    "trace_sha256",
                    "layers_sha256",
                },
                "unexpected game fields",
            )
            order = game["order"]
            require(
                sorted(order) == list(range(4)) and all(type(k) is int for k in order),
                "invalid finish order",
            )
            points = 4 - order.index(order[0] ^ 2)
            require(
                game["seed"] == first + i
                and game["level"] == i + 2
                and game["scores"]
                == [points if j % 2 == order[0] % 2 else -points for j in range(4)]
                and all(positive(game[k]) for k in ("calls", "steps", "verified_scores"))
                and game["calls"] <= game["steps"] <= 440
                and game["calls"] * 2 <= game["verified_scores"] <= game["calls"] * MAX_ROWS
                and all(digest(game[k]) for k in ("trace_sha256", "layers_sha256")),
                "invalid audit game",
            )
    profile = audit["profile"]
    require(set(profile) == {"games", "stages"}, "unexpected profile fields")
    require(len(previous) == len(profile["games"]) == dz.COUNT, "missing profile")
    for p, old, g in zip(profile["games"], previous, audit["review"], strict=True):
        require(
            p == {k: old[k] for k in g if k != "layers_sha256"}
            and all(p[k] == g[k] for k in p if k != "trace_sha256"),
            "fifth round profile mismatch",
        )
    require(set(profile["stages"]) == set(STAGES), "missing stage")
    for key, stats in profile["stages"].items():
        field = "steps" if key in ("observe", "play") else "calls"
        verify_times(stats, sum(g[field] for g in previous))
    x = audit["split_counterexample"]
    if x is not None:
        require(
            set(x)
            == {"seed", "step", "unit", "row", "rows", "changed", "original_hex", "split_hex"}
            and x["seed"] in range(dz.FIRST, dz.FIRST + dz.COUNT)
            and 0 <= x["step"] < previous[x["seed"] - dz.FIRST]["steps"]
            and 0 <= x["unit"] < 512
            and 0 <= x["row"] < x["rows"] <= MAX_ROWS
            and 1 <= x["changed"] <= x["rows"] * 512
            and digest(x["original_hex"], 8)
            and digest(x["split_hex"], 8)
            and x["original_hex"] != x["split_hex"],
            "invalid split counterexample",
        )


def summarize(audit, pairs, previous, wall_ns):
    verify_audit(audit, previous)
    require(len(pairs) == len(SEEDS), "incomplete isolated trials")
    elapsed = audit["elapsed_ns"] + sum(row["elapsed_ns"] for pair in pairs for row in pair)
    require(positive(wall_ns) and elapsed <= wall_ns <= TIMEOUT * 10**9, "total trial budget")
    ratios = []
    for i, (games, pair) in enumerate(zip(audit["blocks"], pairs, strict=True)):
        expected = [{k: v for k, v in g.items() if k != "layers_sha256"} for g in games]
        order = SIDES if i == 0 else SIDES[::-1]
        measures = {}
        for side, row in zip(order, pair, strict=True):
            verify_identity(row, side, audit)
            require(row["games"] == expected, "isolated trace mismatch")
            verify_times(row["timing"], sum(g["steps"] for g in games))
            total = row["setup_ns"] + row["timing"]["total_ns"]
            require(
                positive(row["setup_ns"]) and total <= row["elapsed_ns"],
                "invalid setup",
            )
            measures[side] = (total, row["timing"]["p99_ns"])
        (original, tail), (candidate, slow) = (measures[k] for k in SIDES)
        ok = (
            10 * candidate <= 9 * original
            and 10 * slow <= 11 * tail
            and max(r["peak_rss_bytes"] for r in [audit, *pair]) <= LIMIT
        )
        ratios.append(
            {
                "total_ratio": candidate / original,
                "p99_ratio": slow / tail,
                "eligible": ok,
            }
        )
    return {
        "schema": SCHEMA,
        "wall_ns": wall_ns,
        "id": dz.CASES[0],
        "verdict": "pass",
        "audit": audit,
        "pairs": pairs,
        "ratios": ratios,
        "split_decision": "reject" if audit["split_counterexample"] else "unproven",
        "decision": "local_trial" if all(r["eligible"] for r in ratios) else "retain_original",
    }


def run(assets):
    start = clock()
    deadline = start + TIMEOUT * 10**9

    def process(side, first):
        cmd = [
            sys.executable,
            "-B",
            "-s",
            "-m",
            "benchmarks.backend.danzero_trial",
            "--assets",
            str(assets),
            "--worker",
            side,
            "--first",
            str(first),
        ]
        remaining = (deadline - clock()) / 1e9
        require(remaining > 0, "shared trial deadline")
        try:
            raw = subprocess.check_output(cmd, timeout=remaining, stderr=subprocess.PIPE)
        except subprocess.SubprocessError:
            raise RuntimeError("isolated worker failed or timed out") from None
        return json.loads(raw)

    previous = json.loads(
        Path(__file__).with_name("results").joinpath("danzero.json").read_bytes()
    )["trials"][0]["games"]
    audit = process("audit", dz.FIRST)
    verify_audit(audit, previous)
    pairs = [
        [process(side, first) for side in (SIDES if i == 0 else SIDES[::-1])]
        for i, first in enumerate(SEEDS)
    ]
    return summarize(audit, pairs, previous, clock() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--worker", choices=("audit", *SIDES))
    parser.add_argument("--first", type=int, choices=(dz.FIRST, *SEEDS))
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        report = worker(args.assets, args.worker, args.first) if args.worker else run(args.assets)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - redact all worker failures at CLI boundary
        # Neither subprocess command lines nor exception text belong in public logs.
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
