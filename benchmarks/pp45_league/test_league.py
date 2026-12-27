"""Behaviour checks independent of the stored development outcomes."""
import json
from math import comb
from pathlib import Path
from unittest import TestCase
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import Race, View, deal, deep, summarize, metric
from reply import moments, queries, referee
from pp45.engine import State, DECK, remove
from gpu.sample_fast import sample_hands


class OpeningTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = Race()

    def test_invisible_opponent_and_reject_full_state(self):
        state = deal(961000001)
        with self.assertRaises(ValueError):
            self.race(state)
        view = View.from_state(state)
        alternative = list(state.hands)
        alternative[1-state.turn] = remove(DECK, view.hand)[:15]
        other = View.from_state(State(tuple(alternative), state.turn))
        self.assertNotEqual(alternative[1-state.turn], state.hands[1-state.turn])
        self.assertEqual(view, other)
        self.assertEqual(self.race.opening(view), self.race.opening(other))

    def test_unstaged_recomputation_on_finalists(self):
        # Each survivor must be identical to a single independent 576-sample evaluation.
        view = View.from_state(deal(962000025))
        result = self.race.opening(view)
        ids = result["finalists"]
        self.assertEqual((len(result["ids"]), len(ids), result["rollouts"]), (12, 4, 3456))
        hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, 576)
        scores = self.race.roller.evaluate(view, ids, hands)
        self.assertEqual(result["final"], [[sum(p), sum(s)] for p, s in scores])
        prior = self.race.root.infer(view, (), 0)[0]
        best = max(zip(ids, scores), key=lambda x: (
            (sum(x[1][0])+1.8*sum(x[1][1]))/576+6*prior[x[0]], prior[x[0]], -x[0]))
        self.assertEqual(result["action"], best[0])

    def test_follow_is_deep_and_cutoff_saves_work(self):
        for seed in range(961000001, 961000009):
            state = deal(seed)
            view = View.from_state(state)
            info = self.race.opening(view)
            if len(info["ids"]) < 6:
                self.assertEqual(info["action"], deep.choose(view))
                self.assertLess(info["rollouts"], 3456)
                next_view = View.from_state(state.play(view.actions[info["action"]]))
                self.assertEqual(self.race(next_view), deep.choose(next_view))
                break
        else:
            self.fail("Missing narrow pilot position")

    def test_referee_rejects_bad_score_and_seed(self):
        row = json.loads((Path(__file__).parent/"pilot/games.jsonl").read_text().splitlines()[0])
        with self.assertRaises(ValueError):
            summarize([row], row["seed"] + 1, 1)
        row["games"]["deep"]["race"][0]["score"] += 1
        with self.assertRaises(ValueError):
            summarize([row], row["seed"], 1)

    def test_deal_level_intervals(self):
        # Two split deals always give exactly 50%, with no independent-seat noise.
        self.assertEqual(metric([.5, .5])["ci95"], [.5, .5])
        self.assertEqual(metric([0, 1])["ci95"], [0., 1.])


class ReplyTests(TestCase):
    def test_exact_signed_complement(self):
        # A higher single but no higher pair iff exactly one of three top cards is held.
        row = dict(stock=[3]*10+[0]*3, a=[1, 1, 8], b=[2, 1, 8])
        mean, iid, paired = moments(row)
        p = 3*comb(27, 14)/comb(30, 15)
        self.assertAlmostEqual(mean, p)
        self.assertAlmostEqual(iid, p*(1-p)/144)
        self.assertAlmostEqual(paired, (p-2*p*p)/144)
        row["a"], row["b"] = row["b"], row["a"]
        self.assertEqual(moments(row), (-mean, iid, paired))

    def test_against_referee(self):
        for row, a, b in queries(966000001, 12):
            referee(row, (a, b))


class ComplementTests(TestCase):
    def test_cancellation_and_reinforcement(self):
        import numpy as np
        from variance import variances
        # Perfectly opposite outcomes cancel, identical ones halve effective sample size.
        x = np.array([[-1, 0], [1, 1], [0, -1]], dtype=float)
        independent, opposite = variances(np.vstack((x, -x)))
        np.testing.assert_array_equal(opposite, [0., 0.])
        _, identical = variances(np.vstack((x, x)))
        np.testing.assert_allclose(identical, 2*independent)
