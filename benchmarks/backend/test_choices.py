import math
import unittest
from itertools import product
from unittest.mock import Mock

from benchmarks.backend import choices
from benchmarks.backend.test_ranking import Control
from benchmarks.backend.uniform import Uniform


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.probe = choices.Chooser(Uniform(Control()))

    def test_binary64_order_and_ties(self):
        values = [
            -1e308,
            -1,
            -math.ulp(0.0),
            -0.0,
            0,
            math.ulp(0.0),
            1,
            math.nextafter(1.0, 2.0),
            1e308,
        ]
        for x, y in product(values, repeat=2):
            a, b = map(choices.order_key, (x, y))
            self.assertEqual((a < b, a == b), (x < y, x == y))
        for bad in (True, 2**53 + 1, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                choices.order_key(bad)
        self.assertEqual(self.probe.pick([-0.0, 0.0, -0.1]), 0)
        self.assertEqual(self.probe.ties, 1)

    def test_tuple_encoding_keeps_order_and_room_for_negation(self):
        for arity in (3, 4):
            keys = list(product((-16384, -1, 0, 16383), repeat=arity))
            encoded = [choices.encode_tuple(k) for k in keys]
            self.assertEqual(sorted(set(encoded)), encoded)
            self.assertLess(max(encoded), 2**63)
            self.assertEqual(self.probe.pick(keys, low=True), 0)
        for bad in ((0, 0), (0, 0, True), (-16385, 0, 0), (0, 1, 16384)):
            with self.assertRaises(ValueError):
                choices.encode_tuple(bad)
        with self.assertRaises(ValueError):
            self.probe.pick([(0, 1, 2), (0, 1, 2, 3)])

    def test_no_hit_for_incidental_comparisons_or_forced_moves(self):
        self.assertEqual(self.probe.tempo(0, -7), 0)
        self.assertEqual(self.probe.reserve(iter(()), default=27), 27)
        self.assertEqual(self.probe.pick([0]), 0)
        self.assertEqual(self.probe.calls, 0)
        self.assertEqual(self.probe.tempo({0: 0.25, 1: 0.26}.values()), 0.26)
        self.assertEqual(self.probe.calls, 1)

    def test_follow_only_selects_the_weakest_matching_response(self):
        rule = Mock(return_value="fallback")
        raw = {
            "trace": [(1, "5")],
            "actions": ["8", "7", "66", "pass"],
            "types": {k: [(("single", 1), i)] for i, k in enumerate(("5", "7", "8"))},
        }
        raw["types"]["66"] = [(("pair", 2), 1)]
        state = {"raw_obs": raw}
        self.assertEqual(self.probe.follow(None, state, rule), "7")
        rule.assert_not_called()
        raw["actions"] = ["66", "pass"]
        self.assertEqual(self.probe.follow(None, state, rule), "fallback")
        raw["trace"] += [(2, "pass"), (0, "pass")]
        self.assertEqual(self.probe.follow(None, state, rule), "fallback")
        self.assertEqual(self.probe.calls, 1)
        self.assertEqual(rule.call_count, 2)
