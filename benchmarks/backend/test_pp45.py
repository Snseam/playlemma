"""No Chalkstub installation, native PP45 build or model files needed."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from pp45.engine import deal
from pp45.player import View

from benchmarks.backend import pp45
from engines.pp45 import objectives


class UnitCPU:
    """Independent integer sums. Deliberately omit D0's single winning index."""

    def solve_batch(self, requests):
        return [
            SimpleNamespace(denominator=sum(weights), numerators=tuple(map(sum, matrix)))
            for _, _, weights, matrix in requests
        ]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.state = deal(890100001)
        self.view = View.from_state(self.state)

    def reference(self, objective, values):
        rows = [(i, net, win) for i, (net, win) in zip((6, 40, 45), values)]
        return objectives._report(self.view, objective, rows, False, "v12-common-world-rollout", 2, "")

    def test_primary_ties_secondary_preference_and_lowest_legal_index(self):
        # The last two proposals share both values. D0's first maximum alone
        # cannot implement the secondary preference in any of these cases.
        for objective, first, second, values in (
            ("net", ([1, -1], [1, -1]), ([0, 0], [1, 1]), [(0.0, 0.5), (0.0, 1.0)]),
            ("win", ([-3, 1], [-1, 1]), ([2, 4], [-1, 1]), [(-1.0, 0.5), (3.0, 0.5)]),
            ("balanced", ([0, 0], [1, 1]), ([3, 3], [-1, 1]), [(0.0, 1.0), (3.0, 0.5)]),
        ):
            with self.subTest(objective=objective):
                expected = self.reference(objective, values + values[1:])
                raw = [first, second, second]
                for backend in (None, UnitCPU()):
                    result = pp45.replay(self.view, expected, raw, backend)
                    self.assertIsNot(result, expected)
                    self.assertEqual(result, expected)
                    self.assertEqual(result.best_indices, (6, 40, 45))
                    self.assertEqual(result.choice, 40)

    def test_history_and_non_rollout_paths_are_never_reduced(self):
        cpu = Mock()
        ref = self.reference("win", [(1.2345, 0.50000000001)])
        follow = View.from_state(self.state.play(self.state.actions()[0]))
        self.assertIs(pp45.replay(follow, ref, None, cpu), ref)
        for method in ("exact-one-card", "forced", "network-fallback"):
            original = replace(ref, method=method)
            self.assertIs(pp45.replay(self.view, original, None, cpu), original)
        cpu.solve_batch.assert_not_called()

    def test_malformed_rollout_and_native_errors_do_not_count_as_success(self):
        ref = self.reference("net", [(1.0, 1.0)])
        raw = [([1, 1], [1, 1])]
        for invalid in ([], raw * 2, [([1], [1, 1])]):
            with self.assertRaisesRegex(ValueError, "shape"):
                pp45.replay(self.view, ref, invalid, UnitCPU())
        cpu = Mock()
        for error in (
            ValueError("rejected"),
            SimpleNamespace(denominator=3, numerators=(2,)),
            SimpleNamespace(denominator=2, numerators=()),
        ):
            cpu.solve_batch.return_value = [error, error]
            with self.assertRaises(ValueError):
                pp45.replay(self.view, ref, raw, cpu)

    def test_mismatch_on_nonwinning_action_fails_trial(self):
        ref = self.reference("net", [(1.0, 1.0), (2.0, 1.0)])
        roller = Mock()
        roller.evaluate.return_value = [([0, 0], [1, 1]), ([2, 2], [1, 1])]
        with self.assertRaisesRegex(ValueError, "report mismatch"):
            pp45._trial(self.view, ref, ((), ()), roller, (), UnitCPU())
