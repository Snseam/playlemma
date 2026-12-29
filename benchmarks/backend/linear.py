"""Single-threaded V3 differential replay. Never patch a running game service."""

import argparse
import json
import math
import platform
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from adapters import doudizhu, guandan
from benchmarks.backend import inventory
from benchmarks.backend.doudizhu import bits, require, timing
from benchmarks.backend.guandan import MODEL_SHA256 as GD_SHA256
from engines.doudizhu import bid_model
from engines.guandan import rerank, structure
from projects.doudizhu.rules import View as BidView
from research.guandan.guard import Guard

NET = "guandan/v3/net"
SAFE = "guandan/v3/safe"
BID = "doudizhu/v3/learned-bid-v2-play"
TRIALS = (NET, SAFE, BID)
FIRST = 92007001
DEALS = 8
# benchmarks/doudizhu/bid_protocol.json, sha256.bid_model.json
BID_SHA256 = "8ea38bb985be44f1c1cee78be4b9e660e14f854b8c5a4a6501e4e0d55cd24bfd"


def _load(policy_id):
    require(policy_id in TRIALS, "unsupported V3 policy")
    bidding = policy_id == BID
    policies = inventory.doudizhu() if bidding else inventory.guandan()
    (policy,) = (row for row in policies if row["id"] == policy_id)
    (asset,) = policy["assets"]
    path = inventory.ROOT / asset
    require(path.resolve() == path and path.is_file(), f"missing or indirect model: {asset}")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(digest == (BID_SHA256 if bidding else GD_SHA256), f"unexpected model: {asset}")
    data = json.loads(data)
    if bidding:
        require(data["names"] == list(bid_model.NAMES), "unexpected bid feature order")
        require(data["thresholds"] == list(bid_model.THRESHOLDS), "unexpected bid thresholds")
        model = data
        weights = tuple(data["weights"])
    else:
        require(data["features"] == list(rerank.FEATURES), "unexpected reranker feature order")
        weights = tuple(data["coefficients"])
        model = structure.prior()
        require(model == rerank.Reranker(weights, data["margin"]), "stale V3 prior")
    return model, weights, digest


class _Path:
    """Observe the real scoring boundary once per row on each independent path."""

    def __init__(self, policy_id, model, predict=None):
        self.model = model
        self.bidding = policy_id == BID
        if self.bidding:
            self.choose = partial(bid_model.choose, model=model)
            self.target, self.name = bid_model, "_logit"
        else:
            self.choose = Guard(model) if policy_id == SAFE else model
            self.target, self.name = rerank.Reranker, "predict"
        self.original = getattr(self.target, self.name)
        self.predict = predict
        self.steps = []
        self.calls = []

    def step(self, view, state, play):
        trace = []

        def score(model, features):
            require(model is self.model, "unexpected model binding")
            start = perf_counter_ns()
            if self.predict is None:
                value = self.original(model, features)
                dot = None
            else:
                # GD contrasts include small integer differences of binary flags.
                row = (
                    bid_model._standardize(model, features)
                    if self.bidding
                    else tuple(map(float, features))
                )
                (dot,) = self.predict([row])
                require(type(dot) is float and math.isfinite(dot), "invalid linear score")
                value = model["bias"] + dot if self.bidding else dot
            self.calls.append(perf_counter_ns() - start)
            require(type(value) is float and math.isfinite(value), "invalid model output")
            trace.append((features, value, dot))
            return value

        # A plain function retains Reranker.predict's instance binding. Selection,
        # Guard, sigmoid/calibration, bidding thresholds and V2 play are untouched.
        with patch.object(self.target, self.name, score):
            start = perf_counter_ns()
            action = self.choose(view)
            after = play(state, action)
            self.steps.append(perf_counter_ns() - start)
        return action, after, trace


def _check(original, candidate, view, model, where):
    action, after, expected = original
    other_action, other_after, actual = candidate
    require(len(expected) == len(actual), f"linear call count mismatch at {where}")
    bidding = isinstance(view, BidView)
    forced = len(view.actions if bidding else view.moves) == 1
    if forced:
        require(not actual and action == 0, f"forced move was scored at {where}")
    if bidding:
        require(len(actual) == int(view.landlord is None), f"wrong bid coverage at {where}")
    for (x, score, _), (y, result, dot) in zip(expected, actual, strict=True):
        require(bits(x) == bits(y), f"feature order mismatch at {where}")
        raw = score
        if bidding:
            # A bias can round two adjacent dot products to the same logit.
            row = bid_model._standardize(model, x)
            raw = sum(w * z for w, z in zip(model["weights"], row, strict=True))
        require(bits((raw, score)) == bits((dot, result)), f"raw score mismatch at {where}")
    require(action == other_action, f"action mismatch at {where}")
    require(after == other_after, f"successor mismatch at {where}")
    return forced, len(actual)


def compare(factory, policy_id, *, count=DEALS):
    """Same immutable legal view and starting state, two policy calls and advances."""
    model, weights, digest = _load(policy_id)
    api = doudizhu if policy_id == BID else guandan
    paths = {
        "original": _Path(policy_id, model),
        "candidate": _Path(policy_id, model, factory(weights).predict),
    }
    forced_steps = hit_steps = raw_scores = 0
    for offset in range(count):
        seed = FIRST + offset
        state = api.new_game(seed)
        order = ("candidate", "original") if offset % 2 else ("original", "candidate")
        while api.turn(state) is not None:
            view = state.actor() if policy_id == BID else state.observe()
            results = {name: paths[name].step(view, state, api.play) for name in order}
            where = f"{policy_id}/{seed}/{len(view.history)}"
            forced, rows = _check(results["original"], results["candidate"], view, model, where)
            forced_steps += forced
            hit_steps += rows > 0
            raw_scores += rows
            state = results["original"][1]
    calls = {name: len(path.calls) for name, path in paths.items()}
    require(
        calls["original"] == calls["candidate"] == raw_scores > 0, "no complete linear coverage"
    )
    return {
        "policy_id": policy_id,
        "rules": api.VERSION if policy_id == BID else api.RULES,
        "model_sha256": digest,
        "features": len(weights),
        "first_seed": FIRST,
        "deals": count,
        "steps": len(paths["original"].steps),
        "forced_steps": forced_steps,
        "hit_steps": hit_steps,
        "original_calls": calls["original"],
        "native_calls": calls["candidate"],
        "raw_scores": raw_scores,
        "timing": {name: timing(path.steps) for name, path in paths.items()},
        "linear_timing": {name: timing(path.calls) for name, path in paths.items()},
        "equivalence": "pass",
    }


def evaluate(library):
    from chalkstub.dense import NativeLinear

    return {
        "schema": "playlemma.linear/v1",
        "backend": "chalkstub",
        "library_sha256": sha256(library.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "scope": "All seats, independent deals (GD level 2), one row per predict. "
        "Timing includes observed policy and play, excluding view creation, initialization, "
        "patch setup and comparison. "
        "Linear timing covers Reranker.predict or _logit. Shared caches, diagnostic only.",
        "trials": [compare(partial(NativeLinear, library), key) for key in TRIALS],
        "equivalence": "pass",
        "verdict": "diagnostic",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path, help="trusted binary64 library")
    print(json.dumps(evaluate(parser.parse_args().library), allow_nan=False, sort_keys=True))
