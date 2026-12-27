"""Regression tests for offline policies, public certificates and lab review."""
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

from engines.guandan import endgame, policy, review, structure, tempo
from research.guandan import guard, lab
from projects.guandan.cards import legal, parse
from projects.guandan.game import Tribute, deal
from research.guandan import mixed
from research.guandan.certificates import enumerate_worlds, reference


def position(seed, level, step):
    state = deal(seed, level)
    for _ in range(step - 1):
        state = state.play(policy.choose(state.observe()))
    return state


class CertificateTests(unittest.TestCase):
    def test_duel_and_unanswerable_equal_card(self):
        state = position(84570002, 3, 79)
        obs = state.observe()
        self.assertEqual(obs.hand, parse("♣7 ♣J"))
        self.assertEqual(endgame.unseen(obs), parse("♥J"))
        cert = endgame.solve(obs)
        self.assertEqual(cert.values, (1, 2))
        self.assertEqual(reference(state), (cert.values, 1))
        self.assertIsNone(endgame.solve(obs, max_nodes=0))
        self.assertIsNone(endgame.solve(obs, max_cards=2))
        self.assertEqual(tempo.choose(obs), 1)
        self.assertEqual(structure.choose(obs), 1)
        report = structure.compare(obs, "win")
        self.assertEqual(report.best, (0, 1))
        self.assertEqual(set(report.values.values()), {1})
        with self.assertRaises(ValueError):
            endgame.unseen(replace(obs, history=()))

    def test_relay_preserves_the_wildcard(self):
        state = position(84760086, 9, 74)
        self.assertEqual(endgame.solve(state.observe()).values, (-1, -2))
        state = state.play(0).play(0)
        self.assertIsNone(state.target)
        for play in ("♣3 ♥9", "♦9", "♠4"):
            i = next(i for i, m in enumerate(state.actions()) if m.cards == parse(play))
            state = state.play(i)
            if state.turn is not None:
                self.assertEqual(len(state.actions()), 1)
                state = state.play(0)
        self.assertEqual(state.scores[1], -1)

    def test_hidden_information_and_allocation_oracle(self):
        state = position(84570117, 14, 74)
        obs = state.observe()
        cert = endgame.security(obs)
        self.assertEqual(cert.values, (1, 1, 2, 1))
        self.assertEqual(reference(state), (cert.values, 4))
        for world in enumerate_worlds(state):
            other = replace(world, history=state.history).observe()
            self.assertEqual(other, obs)
            self.assertEqual(tempo.choose(other), 2)
            self.assertEqual(structure.choose(other), 2)
        self.assertIsNone(endgame.security(obs, max_nodes=0))
        self.assertIsNone(mixed.solve(obs, max_rows=0))
        for gated in (replace(obs, resisted=True), replace(obs, tribute=(Tribute(1, 2, 8, 9),))):
            self.assertIsNone(endgame.security(gated))
            self.assertIsNone(mixed.solve(gated))
            self.assertIsNone(structure.compare(gated))

    def test_two_different_objectives_on_one_hand(self):
        obs = lab.prior_turn(84570117, 14, 74)
        robust = mixed.solve(obs)
        average = mixed.solve(obs, average=True)
        self.assertEqual(robust.value, 2)
        self.assertEqual(average.value, Fraction(9, 4))
        self.assertEqual(average.payoffs, (2, 2, 2, 3))
        for answer in (robust, average):
            self.assertEqual(answer.probabilities, (0, 0, 1, 0))
            self.assertGreater(answer.proof.pivots, 0)
        other = mixed.solve(lab.prior_turn(84570010, 11, 78))
        self.assertEqual(sum(other.probabilities), 1)
        self.assertLess(max(other.probabilities), 1)
        self.assertEqual(min(other.payoffs), other.value)

    def test_exact_lp_upper_bound_and_corruption(self):
        # Guessing heads/tails against an informed adversary who must choose
        # a side before the private coin. A pure guess guarantees zero.
        p = mixed.Program(3)
        heads, tails, guarantee = p.var(), p.var(), p.var()
        p.bound({heads: 1, tails: 1}, 1)
        p.bound({guarantee: 1, heads: -1})
        p.bound({guarantee: 1, tails: -1})
        objective = {guarantee: 1}
        answer = p.solve(objective)
        self.assertEqual(answer.primal, (Fraction(1, 2),) * 3)
        self.assertEqual(answer.value, Fraction(1, 2))
        with self.assertRaises(ValueError):
            p.verify(objective, replace(answer, dual=(0, 0, 0)))
        with self.assertRaises(ValueError):
            p.verify(objective, replace(answer, primal=(1, 1, 1)))


class ResearchPolicyTests(unittest.TestCase):
    def test_guard_cannot_lower_a_duel_score(self):
        from benchmarks.guandan.endings.guard_audit import continuation
        state = position(84760099, 9, 75)
        obs = state.observe()
        self.assertEqual(policy.choose(obs), 0)
        self.assertEqual(lab.PLAYERS["V2safe"](obs), 2)
        self.assertEqual([guard.correct(obs, i) for i in range(3)], [2, 2, 2])
        self.assertEqual(continuation(state.play(2), obs.seat), -1)
        # Never replace a proposal before the two-team duel is public.
        hidden = lab.prior_turn(84760046, 8, 77)
        self.assertEqual(guard.correct(hidden, 1), 1)
        self.assertEqual(endgame.security(hidden).values, (2, 1))
        with self.assertRaises(ValueError):
            guard.correct(obs, -1)

    def test_same_public_state_and_bomb_conservation(self):
        for seed in (2, 6, 21):
            state = deal(seed)
            hands = list(state.hands)
            i, j = state.turn ^ 1, state.turn ^ 3
            hands[i], hands[j] = hands[j], hands[i]
            alternate = replace(state, hands=tuple(hands))
            for actor in (structure.choose, tempo.choose):
                self.assertEqual(actor(state.observe()), actor(alternate.observe()))
        hand = parse("♠3 ♠3 ♠4 ♠5 ♠6 ♠7 ♣3 ♦3 ♥3 ♥2")
        bombs, loose = tempo._reserve(hand, legal(hand, 2), 2)
        self.assertEqual(len(bombs), 2)
        used = Counter(c for m in bombs for c in m.cards)
        self.assertEqual(used + Counter(loose), Counter(hand))

    def test_unestimated_move_and_reproducible_samples(self):
        state = deal(84400001)
        seen = False
        while state.turn is not None:
            obs = state.observe()
            if len(obs.moves) >= 4:
                comp = structure.compare(obs)
                if comp and comp.mode == "sample":
                    index = next(i for i in range(len(obs.moves)) if i not in comp.values)
                    report = review.analyze(obs, "V4", index)
                    self.assertEqual(report["choice"], structure.choose(obs))
                    self.assertIsNone(report["actions"][index]["value"])
                    self.assertFalse(report["exact"])
                    self.assertEqual(report, review.analyze(obs, "V4"))
                    seen = True
                    break
            state = state.play(policy.choose(obs))
        self.assertTrue(seen)

    def test_lab_matches_research_decisions(self):
        state = deal(84600123, 7)
        while state.turn is not None:
            obs = state.observe()
            for name in ("V4", "V5"):
                report = review.analyze(obs, name, len(obs.moves) - 1)
                self.assertEqual(report["choice"], lab.PLAYERS[name](obs))
                self.assertEqual([r["index"] for r in report["actions"]], list(range(len(obs.moves))))
                json.dumps(report, ensure_ascii=False, allow_nan=False)
            state = state.play(lab.PLAYERS[("V4", "V5")[obs.seat % 2]](obs))
        self.assertEqual(sum(state.scores), 0)
        self.assertEqual(sorted(state.order), list(range(4)))

    def test_human_navigation_and_invalid_input(self):
        obs = deal(3333).observe()
        capture = io.StringIO()
        with patch("builtins.input", side_effect=["m", "h", "-1", "0"]), redirect_stdout(capture):
            self.assertEqual(lab.human(obs), 0)
        self.assertIn("推荐", capture.getvalue())
        self.assertIn("有效编号", capture.getvalue())
        with self.assertRaises(ValueError):
            review.analyze(obs, include=True)
        with self.assertRaises(ValueError):
            lab.prior_turn(3, 2, 0)


if __name__ == "__main__":
    unittest.main()
