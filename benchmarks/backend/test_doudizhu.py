import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from benchmarks.backend import doudizhu as trial
from engines.doudizhu import compact
from projects.doudizhu.rules import deal


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.state = deal(55).step(3)
        self.view = self.state.actor()

    def test_same_deal_both_teams_and_scope(self):
        original = compact.predict
        result = trial.replay(trial.control, trial.SEEDS[2], 1, paired=True)
        self.assertIs(compact.predict, original)
        self.assertGreater(result["model_calls"], 0)
        self.assertEqual(result["fallbacks"], 0)
        self.assertEqual(result["paired_outcomes"]["win_credit"], 0.5)
        self.assertEqual(result["paired_outcomes"]["team_net"], 0)
        self.assertEqual(result["games"][0]["trajectory"], result["games"][1]["trajectory"])

    def test_nonfinite_truncated_and_failed_paths_are_not_backend_success(self):
        def missing(model):
            raise OSError("missing library")

        def oversized(rows):
            raise OverflowError("cannot encode")

        for factory in (
            missing,
            lambda m: oversized,
            lambda m: lambda rows: [],
            lambda m: lambda rows: [float("nan")] * len(rows),
        ):
            scorer = trial.Scorer(factory)
            self.assertEqual(scorer(self.view), compact.predict(self.view))
            self.assertEqual(scorer.calls, 0)
            with self.assertRaisesRegex(ValueError, "fallback"):
                scorer.verify(self.view, "fixture")

    def test_finite_score_error_is_detected_even_if_legal(self):
        def wrong(model):
            return lambda rows: [0.0] * len(rows)

        scorer = trial.Scorer(wrong)
        scorer(self.view)
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            scorer.verify(self.view, "fixture")
        self.assertEqual((scorer.calls, scorer.rows), (0, 0))

    def test_no_hidden_hand_or_stale_model(self):
        hands = list(self.state.hands)
        a, b = (self.view.seat + 1) % 3, (self.view.seat + 2) % 3
        hands[a], hands[b] = hands[b], hands[a]
        other = replace(self.state, hands=tuple(hands)).actor()
        self.assertEqual(self.view, other)
        scorer = trial.Scorer(trial.control)
        self.assertEqual(scorer(other), compact.predict(self.view))
        scorer.verify(self.view, "fixture")
        model = deepcopy(compact.load())
        model["bias"][0] += 10.0
        with patch.object(compact, "load", return_value=model):
            self.assertEqual(scorer(self.view), compact.predict(self.view))
            self.assertEqual(scorer.fallbacks, 1)
