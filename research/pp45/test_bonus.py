"""Rule switches must change optimal continuations as well as the first move."""
from dataclasses import replace
from fractions import Fraction
import unittest

from research.pp45.bonus import prepare
from research.rule_variants import ending
from pp45.endings import bomb_case
from pp45.engine import legal, parse, plays
from pp45.player import View


def position(cards, target=None):
    hand = parse(cards)
    history = ((1, target),) if target else ()
    return View(hand, 1, 0, target, (0, 0), history, legal(hand, 1, target))


class BonusTests(unittest.TestCase):
    def test_one_point_changes_the_best_move(self):
        view = View.from_state(bomb_case())
        policy = prepare(view)
        for bonus, kind, value in [(1, "four", 1), (2, "bomb", Fraction(17, 16)),
                                   (10, "bomb", Fraction(145, 16)), (1, "four", 1)]:
            choice, values = policy.evaluate(bonus)
            self.assertEqual((view.actions[choice].kind, values[choice]), (kind, value))
            self.assertEqual(values, ending(view, bonus))

    def test_same_first_move_needs_different_followups(self):
        view = position("33334562")
        policy = prepare(view)
        single = next(i for i, a in enumerate(view.actions) if a.kind == "single")
        # After the 2, finish with four-with-three or collect a bomb and play on.
        self.assertEqual(policy.evaluate(0)[1][single], 1)
        self.assertEqual(policy.evaluate(10)[1][single], Fraction(317, 37))
        for bonus in (0, 2, 3, 10):
            self.assertEqual(policy.evaluate(bonus)[1], ending(view, bonus))

    def test_uncovered_and_covered_bombs(self):
        target = next(m for m in plays(parse("5555")) if m.kind == "bomb")
        for cards, value in [("3467", -9), ("6666", 6)]:
            view = position(cards, target)
            self.assertEqual(prepare(view).evaluate(5), (0, (value,)))
            self.assertEqual(prepare(view), prepare(replace(view, bombs=(1, 0))))

    def test_reject_out_of_scope_changes(self):
        view = View.from_state(bomb_case())
        for invalid in (replace(view, opp_n=2), replace(view, actions=view.actions[1:])):
            with self.assertRaises(ValueError):
                prepare(invalid)
        policy = prepare(view)
        for bonus in (True, -1, 2.5):
            with self.assertRaises(ValueError):
                policy.evaluate(bonus)
