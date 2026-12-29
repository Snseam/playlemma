"""Single-process DDZ54 replay. Never install this observer in a service."""

import argparse
import json
import math
import platform
import resource
import struct
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from adapters import doudizhu as api
from engines.doudizhu import compact, endplay
from projects.doudizhu import rules

MODEL_SHA256 = "ef205624aceb8fa8f19c0ab1b602ad363ba421714f2a5b90856baebe5c4a6ec4"
SEEDS = (92001001, 92002001, 92003001)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bits(values):
    return struct.pack(f"<{len(values)}d", *values)


class Scorer:
    """Use the same visible features and fixed parameters for the entire trial."""

    def __init__(self, factory, version="v4.1"):
        self.version = version
        self.factory = factory
        self.original = compact.predict
        self.model = self.score = None
        self.pending = []
        self.calls = self.rows = self.fallbacks = 0

    def __call__(self, view):
        model = compact.load()
        try:
            if self.score is None:
                self.model = deepcopy(model)
                self.score = self.factory(self.model)
            if self.model != model:
                raise ValueError("model changed")
            scores = list(self.score(compact.features(view)))
            if len(scores) != len(view.actions) or not all(
                type(x) is float and math.isfinite(x) for x in scores
            ):
                raise ValueError("incomplete or invalid scores")
        except (OSError, RuntimeError, TypeError, ValueError, ArithmeticError, MemoryError):
            self.fallbacks += 1
            return self.original(view)
        self.pending.append(tuple(scores))  # Before proof and finishing bonuses.
        return scores

    def verify(self, view, where):
        require(not self.fallbacks, f"fallback at {where}")
        if self.pending:
            require(len(self.pending) == 1, f"unexpected call count at {where}")
            raw = self.pending.pop()
            require(bits(raw) == bits(self.original(view)), f"raw score mismatch at {where}")
            self.calls += 1
            self.rows += len(raw)


def control(model):
    return lambda rows: [compact._score(row, model) for row in rows]


def _choose(state, variant, scorer, times):
    # Limit substitution to a synchronous step in this dedicated CLI process.
    # The frozen source manifests for legacy tournaments must remain reproducible.
    with patch.object(compact, "predict", scorer if variant == "candidate" else scorer.original):
        start = perf_counter_ns()
        # The service now selects V9. This experiment compares V4 and V4.1 only.
        choose = endplay.choose if scorer.version == "v4.1" else compact.choose
        move = choose(state.actor())
        after = api.play(state, move)
        times[variant].append(perf_counter_ns() - start)
    return move, after


def _game(seed, scorer, times, candidate_first, candidate_as_landlord):
    state = api.new_game(seed)
    actions = []
    while api.turn(state) is not None:
        require(len(actions) < 165, "too many actions")
        order = ("candidate", "original") if candidate_first else ("original", "candidate")
        results = {name: _choose(state, name, scorer, times) for name in order}
        where = f"{seed}/{len(actions)}"
        scorer.verify(state.actor(), where)
        require(results["original"] == results["candidate"], f"decision or state mismatch at {where}")
        # Both paths play the same auction. Exchange sides only once the contract is fixed.
        use = state.landlord is not None and (state.turn == state.landlord) == candidate_as_landlord
        index, state = results["candidate" if use else "original"]
        actions.append(index)
    scores = api.result(state)["scores"]
    require(sum(scores) == 0, "unbalanced settlement")
    net = scores[state.landlord] if state.landlord is not None else 0
    return {
        "landlord": state.landlord,
        "candidate_net": net if candidate_as_landlord else -net,
        "turns": len(actions),
        "trajectory": sha256(json.dumps([actions, scores]).encode()).hexdigest(),
    }


def timing(samples):
    ordered = sorted(samples)

    def percentile(p):
        return ordered[math.ceil(len(ordered) * p / 100) - 1]

    return {
        "total_ns": sum(samples),
        "p50_ns": percentile(50),
        "p95_ns": percentile(95),
        "p99_ns": percentile(99),
        "samples_ns": samples,
    }


def replay(factory, first, count, paired, version="v4.1"):
    require(version in ("v4", "v4.1"), "unsupported compact version")
    scorer = Scorer(factory, version)
    times = {"original": [], "candidate": []}
    games = []
    for i in range(count):
        for side in (True, False) if paired else (True,):
            games.append(_game(first + i, scorer, times, (i % 2 == 0) != side, side))
        if paired:
            a, b = games[-2:]
            require(
                a["landlord"] == b["landlord"]
                and a["trajectory"] == b["trajectory"]
                and a["candidate_net"] == -b["candidate_net"],
                "paired deal diverged",
            )
    require(scorer.calls > 0 and not scorer.fallbacks, "no complete backend coverage")
    report = {
        "first_seed": first,
        "deals": count,
        "paired": paired,
        "games": games,
        "steps": len(times["original"]),
        "model_calls": scorer.calls,
        "raw_scores": scorer.rows,
        "fallbacks": scorer.fallbacks,
        "timing": {k: timing(v) for k, v in times.items()},
    }
    if paired:
        # These per-deal results are identically zero/one half under exact replay.
        # They establish identity on these deals, not a population strength bound.
        report["paired_outcomes"] = {
            "draw_deals": sum(g["landlord"] is None for g in games[::2]),
            "win_credit": sum(
                0.5 if not g["candidate_net"] else int(g["candidate_net"] > 0) for g in games
            )
            / len(games),
            "team_net": sum(g["candidate_net"] for g in games) / len(games),
        }
    return report


def evaluate(library, first, version):
    start = perf_counter_ns()
    require(sha256(compact.WEIGHTS.read_bytes()).hexdigest() == MODEL_SHA256, "unexpected weights")
    factory = control
    if library is not None:
        from chalkstub.dense import NativeScorer

        def factory(model):
            return NativeScorer(library, **model).predict

    data = replay(factory, first, 16, paired=first == SEEDS[-1], version=version)
    original = data["timing"]["original"]
    candidate = data["timing"]["candidate"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    elapsed = (perf_counter_ns() - start) / 1e9
    limits = {
        "total": candidate["total_ns"] * 10 <= original["total_ns"] * 9,
        "tail": candidate["p99_ns"] * 10 <= original["p99_ns"] * 11,
        "memory": rss <= 512 * 1024 * 1024,
        "wall": elapsed <= 180,
    }
    files = [Path(m.__file__) for m in (api, compact, endplay, rules)] + [Path(__file__)]
    data.update(
        schema="playlemma.ddz54-backend/v1",
        rules=rules.VERSION,
        version=version,
        model_sha256=MODEL_SHA256,
        files={
            str(p.resolve().relative_to(Path(__file__).resolve().parents[2])): sha256(
                p.read_bytes()
            ).hexdigest()
            for p in files
        },
        python=platform.python_version(),
        machine=platform.machine(),
        backend="chalkstub" if library else "python-control",
        library_sha256=sha256(library.read_bytes()).hexdigest() if library else None,
        peak_rss_bytes=rss,
        elapsed_s=elapsed,
        limits=limits if library else None,
        verdict=("pass" if all(limits.values()) else "hold") if library else "control",
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path, help="trusted local binary64 scoring library")
    mode.add_argument(
        "--control", action="store_true", help="use the public Python scorer on both sides"
    )
    parser.add_argument("--first", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--version", choices=("v4", "v4.1"), default="v4.1")
    args = parser.parse_args()
    result = evaluate(args.library, args.first, args.version)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return int(result["verdict"] == "hold")


if __name__ == "__main__":
    raise SystemExit(main())
