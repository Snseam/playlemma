"""Offline PP45 Phase 2 network and behavior-model differential replay."""

import argparse
import json
import math
import platform
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from phase2 import opponent, strategy, stronger, value
from pp45.engine import deal, legal
from pp45.player import View

from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.inventory import PP, ROOT

FIRST, COUNT = 92006001, 2
CONFIGS = (
    "net1",
    "net2",
    "v3",
    "posterior",
    "v3fast",
    "v3uniform",
    "v4",
    "v4plain",
    "v4wide",
    "v4lite",
)


def model_hashes():
    pins = json.loads((ROOT / PP / "SHA256SUMS.json").read_bytes())
    hashes = {}
    for name in ("value_1", "value_2", "opponent_model"):
        key = f"phase2_data/{name}.json"
        digest = sha256((ROOT / PP / key).read_bytes()).hexdigest()
        require(digest == pins[key], f"unverified model {name}")
        hashes[key] = digest
    return hashes


def used_value(config, mode, view):
    # rank_actions may ask for scores before deciding to skip shrinkage.
    return (
        mode in ("net1", "net2", "network-fallback")
        or config in ("v3", "v3fast", "v3uniform")
        and mode in ("uniform", "weighted")
        and all(len(m.cards) < len(view.hand) for m in view.actions)
    )


class Probe:
    """Keep original policy routing, priors, centering and normalization."""

    def __init__(self, tanh, linear):
        self.tanh, self.linear = tanh, linear
        self.value_models = {}
        self.behavior = None
        self.checks = []
        self.calls = Counter(value=0, discarded=0, behavior=0)
        self.rows = Counter(value=0, behavior=0)
        self.cached = lru_cache(maxsize=20000)(self.predict)
        self.original_softmax = opponent._softmax
        self.original_predictions = value.predictions
        self.fallbacks = 0

    def predict(self, hand, count, target, stage=2):
        moves = legal(hand, count, target)
        if len(moves) < 2:
            return (0.0,) * len(moves)
        net = value.load(stage)
        if stage not in self.value_models:
            self.value_models[stage] = self.tanh(net["hidden"], net["bias"], net["out"])
        rows = [value.encode(hand, count, target, m) for m in moves]
        scorer = self.value_models[stage]
        raw = scorer.predict(rows)
        if raw is None and getattr(scorer, "failure", None):
            # Re-encode the public view with the untouched Python policy.
            self.fallbacks += 1
            return self.original_predictions(hand, count, target, stage)
        self.record("value", rows, raw, net)
        mean = sum(raw) / len(raw)
        return tuple(v - mean for v in raw)

    def softmax(self, rows, weights):
        if self.behavior is None:
            self.behavior = (tuple(weights), self.linear(weights))
        require(tuple(weights) == self.behavior[0], "behavior parameters changed")
        logits = self.behavior[1].predict(rows)
        self.record("behavior", rows, logits, weights)
        high = max(logits)
        exps = [math.exp(x - high) for x in logits]
        total = sum(exps)
        probs = [v / total for v in exps]
        self.checks[-1] += (probs,)
        return probs

    def record(self, kind, rows, raw, model):
        require(
            len(rows) == len(raw) and all(type(v) is float and math.isfinite(v) for v in raw),
            "invalid score batch",
        )
        self.checks.append((kind, rows, raw, model))

    def verify(self, config, mode, view):
        for kind, rows, raw, model, *rest in self.checks:
            if kind == "value":
                expected = [value.score(row, model) for row in rows]
                consumed = used_value(config, mode, view)
            else:
                expected = [sum(a * b for a, b in zip(row, model, strict=True)) for row in rows]
                require(
                    bits(rest[0]) == bits(self.original_softmax(rows, model)),
                    "probability mismatch",
                )
                consumed = True
            require(bits(raw) == bits(expected), f"{kind} score mismatch")
            self.calls[kind if consumed else "discarded"] += 1
            self.rows[kind] += len(raw)
        self.checks.clear()

    @contextmanager
    def instrument(self):
        with ExitStack() as stack:
            for module in (strategy, stronger, value):
                stack.enter_context(patch.object(module, "predictions", self.cached))
            stack.enter_context(patch.object(opponent, "_softmax", self.softmax))
            yield


def compare(config, probe):
    require(config in CONFIGS, "unregistered strategy")
    value.predictions.cache_clear()
    games, modes = [], Counter()
    times = {"original": [], "candidate": []}
    for seed in range(FIRST, FIRST + COUNT):
        state = deal(seed)
        steps = 0
        while state.winner is None:
            decisions = []
            for path in times if seed % 2 else reversed(times):
                with ExitStack() as stack:
                    if path == "candidate":
                        stack.enter_context(probe.instrument())
                    start = perf_counter_ns()
                    view = View.from_state(state)
                    index, mode = strategy.choose(view, config)
                    require(
                        type(index) is int and 0 <= index < len(view.actions),
                        "illegal action",
                    )
                    after = state.play(view.actions[index])
                    times[path].append(perf_counter_ns() - start)
                if path == "candidate":
                    probe.verify(config, mode, view)
                    modes[mode] += 1
                decisions.append((index, mode, after))
            require(
                decisions[0] == decisions[1],
                f"trajectory mismatch {config}/{seed}/{steps}",
            )
            state = decisions[0][-1]
            steps += 1
        games.append({"seed": seed, "steps": steps, "scores": state.scores})
    probe.cached.cache_clear()
    return {
        "id": f"pp45/phase2/{config}",
        "games": games,
        "modes": modes,
        "calls": probe.calls,
        "verified_scores": probe.rows,
        "timing": {name: timing(series) for name, series in times.items()},
        "decision": "retain_original",
    }


def run(library):
    from chalkstub.dense import NativeLinear, NativeTanh

    hashes = model_hashes()
    value.load.cache_clear()
    opponent.model_document.cache_clear()
    trials = [
        compare(config, Probe(partial(NativeTanh, library), partial(NativeLinear, library)))
        for config in CONFIGS
    ]
    require(model_hashes() == hashes, "model drift")
    return {
        "schema": "playlemma.phase2/v1",
        "equivalence": "pass",
        "scope": "shared warm caches and observer overhead, no performance or strength inference",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "library_sha256": sha256(library.read_bytes()).hexdigest(),
        "model_sha256": hashes,
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    print(json.dumps(run(parser.parse_args().library), sort_keys=True, allow_nan=False))
