"""Rule-oracle checks. All generated positions use reserved 654000001+ seeds."""
from functools import lru_cache
from random import Random
import unittest

import numpy as np
from pp45.engine import PASS, RANKS, State, deal, legal
from pp45.player import View
from pp45.belief import sample_hands
from .posterior import features, FEATURE_NAMES, D


@lru_cache(maxsize=1)
def corpus():
    cases = []
    for seed in range(654000001, 654000101):
        state = deal(seed)
        rng = Random(seed)
        saved = False
        while state.winner is None:
            view = View.from_state(state)
            if len(view.history) >= 6 and len(view.actions) > 1 and not saved:
                hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, 8)
                if hands:
                    cases.append((view, hands))
                    saved = True
            state = state.play(rng.choice(state.actions()))
        if len(cases) >= 40:
            break
    return tuple(cases)


def previous_decisions(view, hypothesis):
    own = tuple(sorted(view.hand + tuple(c for p,m in view.history if p == view.seat for c in m.cards)))
    enemy = tuple(sorted(hypothesis + tuple(c for p,m in view.history if p != view.seat for c in m.cards)))
    hands = (own, enemy) if view.seat == 0 else (enemy, own)
    state = State(hands, view.history[0][0])
    events = []
    highest_free = -1
    for actor, action in view.history:
        if actor != state.turn:
            raise AssertionError("Public actor mismatch")
        before = state
        state = state.play(action)
        if actor != view.seat and action != PASS:
            if before.target is None and action.kind == "single":
                highest_free = max(highest_free, action.rank)
            events.append((before, action, state.hands[actor], highest_free))
    if state.hands[view.seat] != view.hand or state.hands[1-view.seat] != hypothesis:
        raise AssertionError("Reconstruction mismatch")
    return enemy, events


class PosteriorTests(unittest.TestCase):
    def test_schema_dtype_and_no_history_symmetry(self):
        self.assertEqual(len(FEATURE_NAMES), D)
        self.assertEqual(len(set(FEATURE_NAMES)), D)
        view = View.from_state(deal(654000501))
        hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, 40)
        result = features(view, hands)
        self.assertEqual(result.shape, (40, 128))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, 0)
        self.assertEqual(features(view, ()).shape, (0, 128))

    def test_reverse_reconstructed_initial_and_current_rank_counts(self):
        total = 0
        for view, hands in corpus():
            result = features(view, hands)
            for i, hand in enumerate(hands):
                initial, events = previous_decisions(view, hand)
                if not events:
                    np.testing.assert_array_equal(result[i], 0)
                    continue
                self.assertEqual(len(initial), 15)
                for j, rank in enumerate(RANKS):
                    self.assertEqual(result[i,j], hand.count(rank)/4)
                    self.assertEqual(result[i,13+j], initial.count(rank)/4)
                self.assertTrue(np.isfinite(result[i]).all())
                total += 1
        self.assertGreater(total, 250)

    def test_choice_evidence_against_complete_python_legal_action_lists(self):
        checked = 0
        for view, hands in corpus():
            result = features(view, hands)
            for row, hand in zip(result, hands):
                _, events = previous_decisions(view, hand)
                sums = {True: [], False: []}
                for before, chosen, after, free_rank in events:
                    options = before.actions()
                    family = {m.rank for m in options
                              if m.kind == chosen.kind and len(m.cards) == len(chosen.cards)}
                    smaller = sum(r < chosen.rank for r in family)/13
                    higher = sum(r > chosen.rank for r in family)/13
                    missed = bool(after) and any(m.cards == before.hands[before.turn] for m in options)
                    residual = any(m.cards == after for m in legal(after, len(before.hands[1-before.turn]))) if after else False
                    low = sum(after.count(r) == 1 and r < free_rank for r in RANKS)/13
                    # Public rank indexes and actual comparison ranks have the
                    # same order, so the structural choice tests agree exactly.
                    sums[before.target is None].append((smaller, higher, float(missed), float(residual), low))
                    checked += 1
                for is_lead, offset in ((True,54), (False,80)):
                    values = sums[is_lead]
                    expected = np.mean(values,axis=0) if values else np.zeros(5)
                    for j, field in enumerate((8,9,16,24,17)):
                        self.assertAlmostEqual(row[offset+field], expected[j], places=6)
        self.assertGreater(checked, 400)

    def test_actual_hidden_hand_is_not_an_input(self):
        view, hands = corpus()[0]
        expected = features(view, hands)
        for hidden in hands:
            hs = (view.hand, hidden) if view.seat == 0 else (hidden, view.hand)
            state = State(hs,view.seat,view.target,(0,0),view.history)
            alternate = View.from_state(state)
            self.assertEqual(alternate, view)
            np.testing.assert_array_equal(features(alternate,hands),expected)

    def test_hypothesis_permutation_and_duplicates(self):
        view, hands = corpus()[3]
        expected = features(view, hands)
        order = Random(654000701).sample(range(len(hands)), len(hands))
        np.testing.assert_array_equal(features(view,[hands[i] for i in order]),expected[order])
        np.testing.assert_array_equal(features(view,[hands[0],hands[0]]),expected[[0,0]])

    def test_impossible_physical_hypothesis_rejected(self):
        view,_ = corpus()[0]
        with self.assertRaises(ValueError):
            features(view,[tuple([16]*view.opp_n)])


if __name__ == "__main__":
    unittest.main()
