import json
import os
import unittest
from functools import partial
from unittest.mock import Mock, patch

from phase2 import strategy, stronger
from pp45.engine import Move, legal
from pp45.player import View

from benchmarks.backend import pass_trial as trial
from benchmarks.backend.doudizhu import bits, timing
from benchmarks.backend.pass_score import PassScore

HAND = (5, 6)
MOVE = Move("single", (5,), 5)
SAMPLES = (((3, 4), 1 / 48, 1), ((7, 8), 1 / 48, 0), ((4, 4), 1 / 48, 0))


class PassTests(unittest.TestCase):
    def test_mask_keeps_original_mass_and_order(self):
        model = Mock()
        model.predict.return_value = [9.0, -1.0]
        factory = Mock(return_value=model)
        score = PassScore(factory)
        with patch.object(stronger, "_rollout", side_effect=[5, -4, -3]):
            result = score(HAND, MOVE, SAMPLES)
        self.assertEqual(result, (9.0, MOVE, -1.0, [SAMPLES[0], SAMPLES[2]]))
        factory.assert_called_once_with((1 / 48,) * 3)
        model.predict.assert_called_once_with(([-5, 4, 3], [-5, 0, 3]))
        self.assertEqual((score.calls, score.fallbacks), (1, 0))

    def test_choice_uses_the_supplied_values_and_breaks_ties_by_first(self):
        view = View(HAND, 4, 0, None, (0, 0), (), legal(HAND, 4))
        self.assertEqual(len(view.actions), 2)
        saved = stronger._scored
        for values, winner in (([1.0, 1.0], 0), ([1.0, 2.0], 1)):
            model = Mock()
            model.predict.side_effect = [(v, 0.0) for v in values]
            score = PassScore(Mock(return_value=model))
            with (
                patch.object(stronger, "sample_hands", return_value=((3, 4, 7, 8),)),
                patch.object(stronger, "_scored", score),
            ):
                self.assertEqual(strategy.choose(view, "v4plain"), (winner, "pass-search"))
            self.assertEqual((score.calls, score.fallbacks), (2, 0))
            self.assertIs(stronger._scored, saved)

    def test_invalid_or_missing_scores_recompute_both_returns(self):
        original = stronger._scored(HAND, MOVE, SAMPLES)
        for response in (
            None,
            [8.0],
            [8.0, 1.0, 9.0],
            [1.0, float("nan")],
            [True, 0.0],
            [float("inf"), 1.0],
            OSError(),
        ):
            model = Mock()
            if isinstance(response, Exception):
                model.predict.side_effect = response
            else:
                model.predict.return_value = response
            score = PassScore((Mock(return_value=model)) if response is not None else None)
            self.assertEqual(score(HAND, MOVE, SAMPLES), original)
            self.assertEqual((score.calls, score.fallbacks), (0, 1))

    @unittest.skipUnless(os.getenv("CHALKSTUB_DENSE_LIBRARY"), "requires native dense")
    def test_native_dot_and_missing_library(self):
        from chalkstub.dense import NativeOrderedLinear

        for library in (os.environ["CHALKSTUB_DENSE_LIBRARY"], None):
            score = PassScore(partial(NativeOrderedLinear, library))
            for samples in (SAMPLES, SAMPLES[:1], SAMPLES[1:2], SAMPLES[::-1]):
                want = stronger._scored(HAND, MOVE, samples)
                got = score(HAND, MOVE, samples)
                self.assertEqual(got, want)
                self.assertEqual(bits(got[::2]), bits(want[::2]))
            self.assertEqual((score.calls, score.fallbacks), (4, 0) if library else (0, 4))

    def test_numeric_thresholds(self):
        self.assertTrue(trial.gate((100, 100), (90, 110)))
        self.assertFalse(trial.gate((100, 100), (91, 110)))
        self.assertFalse(trial.gate((100, 100), (90, 111)))


class PassReportTests(unittest.TestCase):
    def test_reject_mismatches_in_both_paths(self):
        report = json.loads((trial.RESULTS / "pp45-pass-trial.json").read_bytes())
        rows = report["workers"]
        for obj, key, value in (
            (rows[0], "native_calls", False),
            (rows[3]["result"], "inner_sha256", "1" * 64),
            (rows[4]["result"], "ties", 0),
            (rows[5]["result"], "final_sha256", "2" * 64),
            (rows[6], "fallbacks", 0),
            (rows[7], "setup_ns", 0),
            (rows[8], "fallbacks", 1),
            (rows[9], "native_calls", 0),
            (rows[10], "peak_rss_bytes", 2**30 + 1),
            (rows[11]["result"], "trace_sha256", "2" * 64),
            (rows[12]["result"]["timing"], "p99_ns", 0),
            (rows[13], "backend_sha256", "e" * 64),
            (rows[14]["result"]["timing"], "samples_ns", [1]),
            (report["sources"], "stronger.py", "a" * 64),
            (report, "workers", rows[:11] + rows[7:11]),
            (report, "workers", rows[:-1]),
        ):
            with (
                self.subTest(key=key),
                patch.dict(obj, {key: value}),
                self.assertRaises(ValueError),
            ):
                trial.joint(report, archived=True)

    def test_faster_timing_cannot_disguise_a_fallback(self):
        report = json.loads((trial.RESULTS / "pp45-pass-trial.json").read_bytes())
        for row in report["workers"][7:]:
            original = row["side"] == "original"
            samples = row["result"]["timing"]["samples_ns"]
            row["setup_ns"] = 1
            row["result"]["timing"] = timing([100 if original else 80] * len(samples))
        self.assertEqual(trial.joint(report, archived=True), "local_trial")
        for row in report["workers"][7:]:
            if row["side"] == "candidate":
                with patch.dict(row, fallbacks=1), self.assertRaises(ValueError):
                    trial.joint(report, archived=True)
                with patch.dict(row, setup_ns=1000):
                    self.assertEqual(trial.joint(report, archived=True), "retain_original")
