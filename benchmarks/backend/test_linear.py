"""Offline V3 controls using only the Python standard library and tracked models."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from benchmarks.backend import linear
from engines.doudizhu import bid_model, player
from engines.guandan import rerank, structure
from projects.doudizhu import rules
from research.guandan import guard


class Control:
    def __init__(self, weights):
        self.weights = weights
        self.rows = []

    def predict(self, rows):
        (row,) = rows
        self.rows.append(row)
        return [sum(a * b for a, b in zip(row, self.weights, strict=True))]


class LinearTests(unittest.TestCase):
    def test_all_policies_real_views_and_independent_counts(self):
        models = []

        def factory(weights):
            models.append(Control(weights))
            return models[-1]

        self.assertEqual(
            linear.TRIALS,
            ("guandan/v3/net", "guandan/v3/safe", "doudizhu/v3/learned-bid-v2-play"),
        )
        self.assertEqual((linear.FIRST, linear.DEALS), (92007001, 8))
        for key in linear.TRIALS:
            with (
                self.subTest(key=key),
                patch.object(guard, "correct", wraps=guard.correct) as correct,
            ):
                trial = linear.compare(factory, key, count=2)  # Both execution orders.
                json.dumps(trial, allow_nan=False)
                self.assertEqual(trial["policy_id"], key)
                self.assertEqual(trial["equivalence"], "pass")
                expected = 2 * trial["steps"] if key == linear.SAFE else 0
                self.assertEqual(correct.call_count, expected)
                rows = models[-1].rows
                self.assertTrue(all(type(x) is float for row in rows for x in row))
                hits = len(rows)
                self.assertGreater(trial["hit_steps"], 0)
                self.assertLessEqual(trial["hit_steps"] + trial["forced_steps"], trial["steps"])
                self.assertEqual(trial["native_calls"], hits)
                self.assertEqual(trial["original_calls"], hits)
                self.assertEqual(trial["raw_scores"], hits)
                if key == linear.BID:
                    self.assertEqual(hits, trial["hit_steps"])
                    self.assertLessEqual(hits, 3 * trial["deals"])
                else:
                    self.assertGreater(trial["forced_steps"], 0)
                    self.assertGreater(hits, trial["hit_steps"])
                for mode in ("original", "candidate"):
                    self.assertEqual(len(trial["timing"][mode]["samples_ns"]), trial["steps"])
                    self.assertEqual(len(trial["linear_timing"][mode]["samples_ns"]), hits)

    def test_unchanged_v2_trajectory_alone_never_counts_as_replacement(self):
        with (
            patch.object(rerank, "candidates", return_value=()),
            self.assertRaisesRegex(ValueError, "no complete linear coverage"),
        ):
            linear.compare(Control, linear.NET, count=1)

    def test_standardized_bid_only_and_original_v2_play(self):
        model, weights, _ = linear._load(linear.BID)
        backend = Control(weights)
        path = linear._Path(linear.BID, model, backend.predict)
        state = rules.deal(linear.FIRST)
        view = state.actor()
        features = bid_model.features(view.hand)
        action, after, trace = path.step(view, state, linear.doudizhu.play)
        self.assertEqual(backend.rows, [bid_model._standardize(model, features)])
        self.assertEqual(trace[0][1], bid_model._logit(model, features))
        self.assertEqual(action, bid_model.choose(view, model))
        self.assertEqual(after, state.step(action))

        state = state.step(3)
        while state.turn is not None:
            view = state.actor()
            action, state, trace = path.step(view, state, linear.doudizhu.play)
            self.assertEqual(action, player.choose(view, "v2"))
            self.assertEqual(trace, [])
            if len(view.actions) == 1:
                self.assertEqual(action, 0)
                break
        else:
            self.fail("fixture never reached a forced play")
        self.assertEqual(len(backend.rows), 1)

    def test_wrong_dot_can_be_hidden_by_bias_and_same_action(self):
        view = rules.deal(linear.FIRST).actor()
        model = {"weights": [0.0], "mean": [0.0], "scale": [1.0], "bias": 1.0}
        original = (0, "after", [((0,), 1.0, None)])
        candidate = (0, "after", [((0,), 1.0, 0.0)])
        linear._check(original, candidate, view, model, "fixture")
        for dot in (-0.0, math.nextafter(0.0, 1.0)):
            self.assertEqual(1.0 + dot, 1.0)
            with self.assertRaisesRegex(ValueError, "raw score"):
                linear._check(original, (0, "after", [((0,), 1.0, dot)]), view, model, "fixture")
        for error, wrong in (
            ("call count", (0, "after", [])),
            ("feature order", (0, "after", [((1,), 1.0, 0.0)])),
            ("action", (1, "after", candidate[2])),
            ("successor", (0, "different", candidate[2])),
        ):
            with self.assertRaisesRegex(ValueError, error):
                linear._check(original, wrong, view, model, "fixture")

    def test_bad_scores_and_failed_calls_restore_both_hooks(self):
        class Wrong(Control):
            def predict(self, rows):
                return [math.nextafter(super().predict(rows)[0], math.inf)]

        predict, logit = rerank.Reranker.predict, bid_model._logit
        for key in (linear.NET, linear.BID):
            with self.assertRaisesRegex(ValueError, "raw score"):
                linear.compare(Wrong, key, count=1)
            self.assertIs(rerank.Reranker.predict, predict)
            self.assertIs(bid_model._logit, logit)
        for invalid in ([], [1.0, 2.0], [0], [math.nan], [math.inf]):
            with (
                patch.object(Control, "predict", return_value=invalid),
                self.assertRaises(ValueError),
            ):
                linear.compare(Control, linear.BID, count=1)
        with (
            patch.object(Control, "predict", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            linear.compare(Control, linear.BID, count=1)
        self.assertIs(bid_model._logit, logit)

    def test_missing_corrupt_and_stale_models_fail_closed(self):
        for key in linear.TRIALS:
            with (
                patch.object(Path, "is_file", return_value=False),
                self.assertRaisesRegex(ValueError, "missing"),
            ):
                linear._load(key)
            with (
                patch.object(Path, "read_bytes", return_value=b"{}"),
                self.assertRaisesRegex(ValueError, "unexpected model"),
            ):
                linear._load(key)
        stale = replace(structure.prior(), margin=0.0)
        with (
            patch.object(structure, "prior", return_value=stale),
            self.assertRaisesRegex(ValueError, "stale"),
        ):
            linear._load(linear.SAFE)
        with (
            patch.object(bid_model, "NAMES", bid_model.NAMES[::-1]),
            self.assertRaisesRegex(ValueError, "feature order"),
        ):
            linear._load(linear.BID)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            linear.compare(Control, "guandan/v4/net", count=1)
