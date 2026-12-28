"""No native libraries, network or external weights required."""

import json
import math
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.backend import phase2, value_trial
from benchmarks.backend.coverage import RESULTS
from benchmarks.backend.doudizhu import timing


class ProbeTests(unittest.TestCase):
    def test_unused_value_has_no_coverage(self):
        view = SimpleNamespace(hand=(1, 2), actions=[SimpleNamespace(cards=(1,))])
        self.assertTrue(phase2.used_value("v3", "weighted", view))
        self.assertFalse(phase2.used_value("posterior", "weighted", view))
        self.assertFalse(phase2.used_value("v4", "pass-search", view))
        view.actions[0].cards = view.hand
        self.assertFalse(phase2.used_value("v3uniform", "uniform", view))
        self.assertTrue(phase2.used_value("v4", "network-fallback", view))
        probe = phase2.Probe(None, None)
        probe.record("value", [[1]], [0.0], {"hidden": [[1.0]], "out": [0.0], "bias": [0.0]})
        probe.verify("posterior", "weighted", view)
        self.assertEqual(dict(probe.calls), {"value": 0, "discarded": 1, "behavior": 0})

    def test_logit_offset_survives_normalization_but_fails_raw_audit(self):
        model = Mock()
        model.predict.return_value = [2.0, 2.0]
        probe = phase2.Probe(None, lambda _: model)
        original = phase2.opponent._softmax
        with self.assertRaisesRegex(ValueError, "score mismatch"), probe.instrument():
            self.assertEqual(phase2.opponent._softmax([[1], [1]], (1.0,)), [0.5, 0.5])
            probe.verify("posterior", "weighted", None)
        self.assertIs(phase2.opponent._softmax, original)
        with self.assertRaisesRegex(ValueError, "parameters changed"):
            probe.softmax([[1]], [2.0])

    def test_failed_optional_batch_recomputes_from_original_view(self):
        # The native buffer is damaged. Its rows cannot feed the reference.
        def broken(rows):
            rows.clear()

        backend = Mock()
        backend.predict.side_effect = broken
        backend.failure = "ValueError"
        model = {"hidden": [[1.0]], "bias": [0.0], "out": [1.0]}
        with (
            patch.object(phase2.value, "predictions", return_value=(0.5, -0.5)) as reference,
            patch.object(phase2.value, "load", return_value=model),
            patch.object(phase2.value, "encode", return_value=(1.0,)),
            patch.object(phase2, "legal", return_value=(0, 1)),
        ):
            probe = phase2.Probe(lambda *_: backend, None)
            with probe.instrument():
                self.assertEqual(phase2.strategy.predictions((3, 4), 1, None, 1), (0.5, -0.5))
            reference.assert_called_once_with((3, 4), 1, None, 1)
            self.assertEqual((probe.fallbacks, probe.calls["value"], probe.checks), (1, 0, []))

    def test_no_partial_or_nonfinite_scores(self):
        for bad in ([], [math.nan], [math.inf], [1], [0.0, 0.0]):
            with self.assertRaises(ValueError):
                phase2.Probe(None, None).record("value", [[1]], bad, {})


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        record = json.loads((RESULTS / "value.json").read_bytes())["trials"][0]
        self.original = record["original"]
        self.candidate = record["candidate"]

    def test_process_trajectory_and_actual_hit(self):
        for field, invalid in (
            ("trajectory_sha256", "different"),
            ("native_calls", 0),
            ("fallbacks", 1),
            ("verified_scores", 0),
            ("steps", 1),
            ("model_sha256", "wrong"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                value_trial.evaluate_pair(self.original, {**self.candidate, field: invalid})

    def test_resource_and_tail_regressions_hold(self):
        original, candidate = map(deepcopy, (self.original, self.candidate))
        original["timing"] = timing([100] * 99)
        candidate["timing"] = timing([50] * 98 + [110])
        self.assertEqual(value_trial.evaluate_pair(original, candidate)["verdict"], "pass")
        candidate["timing"] = timing([50] * 98 + [111])
        self.assertEqual(value_trial.evaluate_pair(original, candidate)["verdict"], "hold")
        candidate["timing"] = timing([50] * 99)
        candidate["peak_rss_bytes"] = 512 * 1024**2 + 1
        self.assertEqual(value_trial.evaluate_pair(original, candidate)["verdict"], "hold")
