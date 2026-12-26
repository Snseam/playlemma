import unittest
from pp45_match import View, paired, player
from pp45.endings import bomb_case


class PairedMatchTests(unittest.TestCase):
    def test_same_deal_and_opposite_seats(self):
        calls = []

        def first(view):
            self.assertIsInstance(view, View)
            self.assertFalse(hasattr(view, "hands"))
            calls.append((view.seat, view.hand, view.history))
            return 0

        games = list(paired(751500001, first, first))
        left, right = games
        self.assertEqual([left.a_seat, right.a_seat], [0, 1])
        self.assertEqual(calls[:len(left.moves)], calls[len(left.moves):])
        self.assertNotEqual(left.a_won, right.a_won)
        self.assertEqual(left.a_net, -right.a_net)

    def test_goals_compare_finishing_moves(self):
        view = View.from_state(bomb_case())
        expected = {"net": "bomb", "balanced": "bomb", "win": "four"}
        for goal, kind in expected.items():
            with self.subTest(goal=goal):
                actor = player(goal)
                self.assertEqual(view.actions[actor(view)].kind, kind)
                self.assertTrue(actor.last_report.exact)

    def test_no_negative_index_shortcut(self):
        with self.assertRaises(ValueError):
            list(paired(751500001, lambda view: -1, lambda view: -1))


if __name__ == "__main__":
    unittest.main()
