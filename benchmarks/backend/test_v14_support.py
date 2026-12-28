"""Hand-counted full deals. No model assets, native build or NumPy required."""

import unittest
from array import array
from dataclasses import replace

from pp45.engine import State, parse
from pp45.player import View

from benchmarks.backend.v14_support import verify_exact


def observation(first, second, turn, moves):
    state = State((parse(first), parse(second)), turn=turn)
    for cards in moves:
        move = next(m for m in state.actions() if m.cards == parse(cards))
        state = state.play(move)
    return View.from_state(state)


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.view = observation(
            "3456789TJQKA552",
            "JJ66778899TT434",
            0,
            ("3456789TJQKA", "", "55", "JJ", "", "66778899TT", "", "4"),
        )
        # Against a reported single the opponent had to play their highest
        # single (4). Only three 3s and two 4s remain eligible in the stock.
        self.hands = ((3, 3), (3, 4), (4, 4))
        self.counts = array("d", [3, 6, 1])

    def test_report_single_and_pair_multiplicities(self):
        self.assertIsNone(verify_exact(self.view, self.hands, self.counts))
        with self.assertRaises(ValueError):
            verify_exact(self.view, self.hands + ((4, 5),), array("d", [3, 6, 1, 2]))

    def test_early_pass_depends_on_later_cards_and_last_pass_excludes_high_cards(self):
        view = observation(
            "KK56789TJQK3334",
            "244566677788899",
            1,
            ("2", "", "44", "KK", "", "56789TJQK", "", "3", "5", ""),
        )
        # Last pass leaves 3334455 eligible. Holding 333 would have formed
        # a bomb with the later single 3, making the first pass illegal.
        hands = tuple(map(parse, ("334", "335", "344", "345", "355", "445", "455")))
        counts = array("d", [6, 6, 3, 12, 3, 2, 2])
        self.assertIsNone(verify_exact(view, hands, counts))
        with self.assertRaises(ValueError):
            verify_exact(view, ((3, 3, 3),) + hands, array("d", [1]) + counts)

    def test_support_order_missing_duplicate_and_noninteger_ranks(self):
        for hands, counts in (
            (self.hands[::-1], self.counts[::-1]),
            (self.hands[:-1], self.counts[:-1]),
            (self.hands + ((4, 4),), array("d", [3, 6, 1, 1])),
            (((3, 3), (4, 3), (4, 4)), self.counts),
            (((3.0, 3), (3, 4), (4, 4)), self.counts),
        ):
            with self.subTest(hands=hands), self.assertRaises(ValueError):
                verify_exact(self.view, hands, counts)

    def test_inexact_nonfinite_and_malformed_counts(self):
        for counts in (
            array("d", [4, 5, 1]),
            array("d", [3, 6.000000000000001, 1]),
            array("d", [3, float("nan"), 1]),
            array("d", [3, 6, float("inf")]),
            array("i", [3, 6, 1]),
            self.counts[:-1],
            memoryview(self.counts).cast("B").cast("d", (3, 1)),
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                verify_exact(self.view, self.hands, counts)

    def test_shared_history_must_replay_and_match_the_view(self):
        history = list(self.view.history)
        seat, move = history[3]
        history[3] = seat, replace(move, rank=12)
        for view in (
            replace(self.view, history=tuple(history)),
            replace(self.view, target=None),
            replace(self.view, opp_n=1),
        ):
            with self.subTest(view=view), self.assertRaises(ValueError):
                verify_exact(view, self.hands, self.counts)
