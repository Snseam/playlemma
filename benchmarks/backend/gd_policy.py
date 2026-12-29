"""Offline GD108 V8/V9 replay. From the repository root with Chalkstub on PYTHONPATH:

python -B -m benchmarks.backend.gd_policy --assets "$ASSETS" --cpu "$CPU_LIB" --dense "$DENSE_LIB"

Only the V8 endgame certificate choice and V9 two-head mean are exposed.
Keep the native float32 networks, sampling, in-search statistics and rule engines intact.
"""

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.inventory import GD, ROOT, guandan, inspect_asset
from projects.guandan.game import RULES, State, deal

FIRST, COUNT = 92017001, 2
BUDGET_NS = 180_000_000_000
LOCKS = {
    "v8": "3b88eb7c8ae3ab9761ce9fec1ff15d5b78a333437bac6d36641b56d1723365eb",
    "v9": "dbdece8537d2d7ae37583c7a0f484b4aee43fd1d470d9fa0ff7331c5ca5ef508",
}
SEARCH = {
    "a1-2000-search-18": {"samples": 18},
    "a1-2000-search-64": {"samples": 64},
    "a1-2000-broad-48": {"samples": -48},
    "a1-2000-broad-48-critic": {"samples": 48, "broad": True, "critic": True},
}
CASES = (
    "guandan/v8/a1-400-actor",
    "guandan/v8/a1-2000-actor",
    "guandan/v8/a2-2000-actor",
    *("guandan/v8/" + name for name in SEARCH),
    "guandan/v9/base-0",
    "guandan/v9/s1-7",
    "guandan/v9/s2-7",
    "guandan/v9/mean-7",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(assets):
    """Use only the experiment checkout for source, authentication and development records."""
    rows = [row for row in guandan() if row["version"] in LOCKS]
    require([row["id"] for row in rows] == list(CASES), "unexpected GD configurations")
    paths = {path for row in rows for path in row["assets"]}
    pins = {path: {} for path in paths}
    for version, expected in LOCKS.items():
        raw = (ROOT / GD / version / "protocol.json").read_bytes()
        require(sha256(raw).hexdigest() == expected, "protocol drift")
        lock = json.loads(raw)["definition"]
        require(lock["rules"] == RULES, "rule drift")
        for path, value in lock["files"].items():
            if path in pins:
                pins[path][version] = value
            elif path.endswith((".py", ".hpp", ".cpp")) or (
                path.startswith(GD + "v9/dev-") and path.endswith(".json")
            ):
                require(digest(ROOT / path) == value, "local source or development record drift")
    manifest = json.loads((ROOT / "manifests/assets.json").read_bytes())
    for entry in manifest["entries"]:
        if entry["kind"] == "file" and entry["path"] in pins:
            pins[entry["path"]]["manifest"] = entry["sha256"]
    hashes = {}
    for path, expected in sorted(pins.items()):
        require(path.split("/")[2] in expected, "no protocol pin")
        asset = inspect_asset(assets, path, expected)
        require(asset["integrity"] == "verified", f"unverified asset {path}")
        hashes[path] = asset["sha256"]
    return rows, hashes


def _player(row, assets, hashes):
    from benchmarks.guandan.v9 import dev
    from research.guandan.v8.native import Actor
    from research.guandan.v8.search import Search
    from research.guandan.v9 import export
    from research.guandan.v9.ensemble import Player

    name, files = row["config"], row["assets"]
    paths = [assets / path for path in files]
    if row["version"] == "v8":
        if name in SEARCH:
            entry = "research/guandan/v8/search.py:Search"
            obj = Search(paths[0], **SEARCH[name])
            arrays = [obj.weights, obj.belief] + ([] if obj.critic is None else [obj.critic])
        else:
            entry = "research/guandan/v8/native.py:Actor"
            obj = Actor(paths[0])
            arrays = [obj.weights]
        require(
            [sha256(x.tobytes()).hexdigest() for x in arrays] == [hashes[p] for p in files],
            "loaded V8 weights differ",
        )
    else:
        parent = assets / GD / "v8/a1"
        directory = assets / GD / "v9"

        def identity(config):
            record = ROOT / GD / f"v9/dev-{config}-DanLM-91310001.json"
            return json.loads(record.read_bytes())["weights"]

        if name == "mean-7":
            entry = "research/guandan/v9/ensemble.py:Player"
            obj = Player(*paths)
            require(
                sha256(obj.first.params).hexdigest() == identity("s1-7")
                and sha256(obj.second.params).hexdigest() == identity("s2-7")
                and sha256(obj.first.params + paths[1].read_bytes()).hexdigest() == identity(name),
                "wrong V9 ensemble",
            )
        else:
            entry = GD + "v9/dev.py:player"
            run, config = name.split("-")
            # Redirect only the data locations used by dev.player and export.bundle.
            with (
                patch.object(dev, "PARENT", parent),
                patch.object(export, "PARENT", parent),
                patch.object(export, "CACHE", directory),
            ):
                obj, packed = dev.player(run, int(config))
            require(sha256(obj.params).hexdigest() == packed == identity(name), "wrong V9 bundle")
    require(row["entrypoint"] == entry and not row["external"], "wrong policy entrypoint")
    return obj


def timed(samples, operation, *args):
    start = perf_counter_ns()
    result = operation(*args)
    samples.append(perf_counter_ns() - start)
    return result


def certificate_best(cpu, values, samples):
    """One deterministic outcome per legal action. Search reads the first tie."""
    require(
        len(values) > 1 and all(type(x) is int and 1 <= abs(x) <= 3 for x in values),
        "bad certificate scores",
    )
    actions = tuple(map(str, range(len(values))))
    result = timed(samples, cpu.solve, actions, [1], [[v] for v in values])
    index = result.index
    require(
        type(index) is int
        and 0 <= index < len(values)
        and result.action == actions[index]
        and result.denominator == 1
        and result.numerators == values
        and all(type(x) is int for x in result.numerators),
        "wrong D0 result",
    )
    return (index, *(i for i, x in enumerate(values) if i != index and x == values[index]))


def ensemble_rank(player, obs, linear, samples):
    """Replace only the binary64 mean in Player.rank, retaining its shortlist and tie order."""
    best, buf, left = player.first.rank(obs)
    if len(left) == 1:
        return best, buf, left
    _, other, right = player.second.rank(obs)
    require(buf == other and len(left) == len(right), "V9 head mismatch")
    # Both inputs are finite binary32 outputs already widened to Python floats.
    # Halving is exact in binary64. Compare every resulting bit against Player.rank.
    scores = timed(samples, linear.predict, zip(left, right, strict=True))
    require(len(scores) == len(left), "missing V9 means")
    return scores.index(max(scores)), buf, scores


def observe_rank(rank, trace):
    def observed(obs, *args):
        index, buf, scores = rank(obs, *args)
        require(
            0 <= index < len(scores) <= 8
            and all(type(x) is float and math.isfinite(x) for x in scores),
            "invalid V9 scores",
        )
        trace.append((index, buf, len(scores), bits(scores)))
        return index, buf, scores

    return observed


@dataclass
class Step:
    action: int
    after: State
    evidence: list
    rows: int
    elapsed_ns: int = field(compare=False)
    native_ns: list = field(compare=False)


def verify(original, candidate):
    require(original == candidate, "GD action, successor or score mismatch")
    require(
        not original.native_ns and len(candidate.native_ns) == int(original.rows > 0),
        "unexpected GD backend call count",
    )


def step(state, teams, name, cpu=None, linear=None):
    """One call of the real policy, including forced moves. No traces feed the other path."""
    actor = teams[state.turn % 2]
    trace, native_ns = [], []
    rows = 0
    with ExitStack() as stack:
        if name in SEARCH:
            from research.guandan.v8 import search

            solve = search.solve
            cert = best = None

            def inspect(obs, **kwargs):
                nonlocal cert, best
                cert = solve(obs, **kwargs)
                if cert is None or cpu is None:
                    return cert
                best = certificate_best(cpu, cert.values, native_ns)
                return SimpleNamespace(best=best)

            stack.enter_context(patch.object(search, "solve", inspect))
        elif not name.endswith("-actor"):
            rank = actor.rank
            if name == "mean-7":
                for head in (actor.first, actor.second):
                    stack.enter_context(patch.object(head, "rank", observe_rank(head.rank, trace)))
                if linear is not None:

                    def rank(obs):
                        return ensemble_rank(actor, obs, linear, native_ns)

            stack.enter_context(patch.object(actor, "rank", observe_rank(rank, trace)))
        start = perf_counter_ns()
        obs = state.observe()
        action = actor(obs)
        require(type(action) is int and 0 <= action < len(obs.moves), "illegal GD move")
        after = state.play(action)
        elapsed = perf_counter_ns() - start
    if name in SEARCH:
        if cert is not None:
            rows = len(cert.values)
            if cpu is None:
                best = cert.best
            require(rows == len(obs.moves) and action == best[0], "wrong certificate choice")
            trace.append((cert.values, best, cert.nodes))
        trace.append((actor.rollouts, actor.changed, actor.proofs))
    elif len(obs.moves) > 1:
        if name.endswith("-actor"):
            n = actor.count.value
            scores = actor.logits[:n]
            require(0 < n <= 512 and all(map(math.isfinite, scores)), "invalid V8 logits")
            trace.append((actor.output.raw[: 14 * n], bits(scores)))
        elif name == "mean-7":
            rows = trace[-1][2]
            require(len(trace) == (3 if rows > 1 else 2), "wrong V9 head count")
            if rows == 1:
                rows = 0
        else:
            require(len(trace) == 1, "missing V9 inference")
    else:
        require(not trace, "forced move scored")
    return Step(action, after, trace, rows, elapsed, native_ns)


def compare(row, assets, hashes, cpu, linear, deadline):
    name = row["config"]
    times = {"original": [], "candidate": []}
    games, native_ns = [], []
    for offset in range(COUNT):
        seed, level = FIRST + offset, 2 + offset
        states = {k: deal(seed, level) for k in times}
        teams = {k: tuple(_player(row, assets, hashes) for _ in range(2)) for k in times}
        trace = sha256()
        steps = calls = scores = 0
        while states["original"].turn is not None:
            require(perf_counter_ns() < deadline and steps < 440, "GD replay limit")
            results = {}
            for side in times if offset == 0 else reversed(times):
                backends = () if side == "original" else (cpu, linear)
                result = step(states[side], teams[side], name, *backends)
                times[side].append(result.elapsed_ns)
                states[side] = result.after
                results[side] = result
            original, candidate = results["original"], results["candidate"]
            verify(original, candidate)
            trace.update(repr((original.action, original.after, original.evidence)).encode())
            native_ns.extend(candidate.native_ns)
            steps += 1
            calls += len(candidate.native_ns)
            scores += original.rows
        left, right = states.values()
        require(left.order == right.order and left.scores == right.scores, "settlement mismatch")
        games.append(
            {
                "seed": seed,
                "level": level,
                "steps": steps,
                "calls": calls,
                "scores": left.scores,
                "order": left.order,
                "verified_scores": scores,
                "trace_sha256": trace.hexdigest(),
            }
        )
    hits = len(native_ns)
    if name in SEARCH:
        scope = "certificate_choice" if hits else "no endgame certificate returned"
    elif name == "mean-7":
        scope = "ensemble_mean" if hits else "no two-head choice"
    else:
        scope = "native float32 scoring and selection, no exposed integer or binary64 reduction"
    return {
        "id": row["id"],
        "games": games,
        "assets": {p: hashes[p] for p in row["assets"]},
        "timing_ns": times,
        "native_ns": native_ns,
        "native_calls": hits,
        "coverage": "partial" if hits else "unchanged",
        "scope": scope,
        "decision": "retain_original",
    }


def run(assets, cpu_path, dense_path):
    start = perf_counter_ns()
    assets = assets.resolve(strict=True)
    require(
        not any(Path(p).resolve().is_relative_to(assets) for p in sys.path),
        "asset tree must not be on the import path",
    )
    rows, hashes = validate(assets)
    libs = digest(cpu_path), digest(dense_path)
    from chalkstub.cpu import NativeCPU
    from chalkstub.dense import NativeLinear

    from research.guandan.v8 import inference, native
    from research.guandan.v9 import build

    cpu = NativeCPU(cpu_path)
    linear = NativeLinear(dense_path, (0.5, 0.5))
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        for module, compile_fn in (
            (native, native.library),
            (inference, inference.build),
            (build, build.library),
        ):
            compile_fn.cache_clear()
            stack.callback(compile_fn.cache_clear)
            stack.enter_context(patch.object(module, "CACHE", Path(tmp)))
        trials = [compare(row, assets, hashes, cpu, linear, start + BUDGET_NS) for row in rows]
    require(validate(assets) == (rows, hashes), "GD source or asset drift")
    require(libs == (digest(cpu_path), digest(dense_path)), "library drift")
    elapsed = perf_counter_ns() - start
    require(elapsed <= BUDGET_NS, "GD batch time limit")
    return {
        "schema": "playlemma.gd-policy/v1",
        "equivalence": "pass",
        "trials": trials,
        "library_sha256": libs[0],
        "dense_library_sha256": libs[1],
        "protocol_sha256": LOCKS,
        "elapsed_ns": elapsed,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "scope": "Same-policy GD108 self-play. Timed steps include observers and shared "
        "caches. No speed or strength inference.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--assets", "--cpu", "--dense"):
        parser.add_argument(option, required=True, type=Path)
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
        report = run(args.assets, args.cpu, args.dense)
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        print(json.dumps({"verdict": "error", "error": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(report, sort_keys=True, allow_nan=False))
