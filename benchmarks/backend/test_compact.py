"""V8 observer checks without native libraries or model files."""

import unittest
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import Mock, patch

from compact import policy

from benchmarks.backend import compact
from benchmarks.backend.test_ranking import Control
from benchmarks.backend.uniform import Uniform


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.view = SimpleNamespace(
            hand=(3, 5), actions=[SimpleNamespace(cards=(r,)) for r in (3, 5)]
        )
        self.rows = {1: ([1, 1, 2], [1, 1, 1]), 0: ([-2, 2, 0], [-1, 1, -1])}
        self.model = Mock()
        self.model.infer.return_value = ([0.0, 0.5], self.rows, None)
        self.original = compact.Probe(self.model)
        self.probe = compact.Probe(self.model, Uniform(Control()))
        self.hands = ((4,), (7,), (9,))

    def decide(self, probe, worlds=8):
        with (
            patch.object(policy, "network", return_value=self.model),
            patch.object(policy, "balanced", return_value=self.hands),
            probe.instrument(),
        ):
            return policy.decide(self.view, worlds=worlds)

    def test_use_actual_world_count_and_both_channels_in_shortlist_order(self):
        self.assertEqual(self.decide(self.original), 1)
        self.assertEqual(self.decide(self.probe), 1)
        self.probe.verify(self.original)
        self.assertEqual(self.probe.native, (4 / 3, 1.0, 0.0, -1 / 3))
        # Numeric equality alone would miss a change on the losing action.
        self.probe.means[2] = -0.0
        with self.assertRaisesRegex(ValueError, "mean"):
            self.probe.verify(self.original)

    def test_equal_copies_floats_generators_and_weighted_means_are_not_hits(self):
        self.probe.infer(self.view, self.hands, 5)
        points = self.rows[1][0]
        self.assertEqual(self.probe.mean(points.copy()), fmean(points))
        self.assertEqual(self.probe.mean([0.125, 0.25]), 0.1875)
        self.assertEqual(self.probe.mean(iter(points)), fmean(points))
        self.assertEqual(self.probe.mean(points, weights=[1, 2, 3]), 1.5)
        self.assertEqual(self.probe.native, ())
        self.assertFalse(self.probe.means)
        with self.assertRaisesRegex(ValueError, "mean order"):
            self.probe.mean(self.rows[1][1])

    def test_network_only_still_calls_infer_and_never_reduces(self):
        self.model.infer.return_value = ([0.0, 0.5], {1: ([], []), 0: ([], [])}, None)
        for probe in (self.original, self.probe):
            self.assertEqual(self.decide(probe, worlds=0), 1)
            self.assertIsNotNone(probe.raw)
            self.assertFalse(probe.means)
        self.probe.verify(self.original)
        self.assertFalse(self.probe.cpu.layouts)

    def test_invalid_or_aliased_rows_never_reach_the_backend(self):
        same = [1] * 3
        for pair in (
            ([1, 2], [1] * 3),
            ([1.0, 2, 3], [1] * 3),
            ([True, 2, 3], [1] * 3),
            ([101, 2, 3], [1] * 3),
            ((1, 2, 3), [1] * 3),
            ([1, 2, 3], [1, 0, 1]),
            (same, same),
        ):
            self.rows[0] = pair
            probe = compact.Probe(self.model, Mock())
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "rollout"):
                self.decide(probe)
            probe.cpu.solve_batch.assert_not_called()

    def test_bad_denominator_or_nonwinning_row_and_incomplete_audit_fail(self):
        self.decide(self.original)
        cpu = Mock()
        for denominator, totals in ((8, (4, 0)), (3, (4,)), (3, (4, 1))):
            probe = compact.Probe(self.model, cpu)
            cpu.solve_batch.return_value = [
                SimpleNamespace(numerators=totals, denominator=denominator),
                SimpleNamespace(numerators=(3, -1), denominator=3),
            ]
            with self.subTest(totals=totals), self.assertRaises(ValueError):
                self.assertEqual(self.decide(probe), 1)
                probe.verify(self.original)
        self.decide(self.probe)
        self.probe.means.pop()
        with self.assertRaisesRegex(ValueError, "mean"):
            self.probe.verify(self.original)

    def test_wrong_model_is_rejected_and_both_local_bindings_are_restored(self):
        network = policy.network
        with self.assertRaisesRegex(ValueError, "unexpected model"), self.probe.instrument():
            policy.decide(self.view, file="small-5.bin")
        self.assertIs(policy.network, network)
        self.assertIs(policy.fmean, fmean)
        self.model.infer.assert_not_called()


class PinTests(unittest.TestCase):
    def test_unpinned_or_conflicting_model_is_rejected(self):
        entry = {
            "id": "pp45/v8/worlds-8",
            "entrypoint": compact.PP + "compact/policy.py:decide",
            "assets": [compact.ASSET],
            "external": [],
            "asset_issues": {},
        }
        asset = {"integrity": "verified", "sha256": compact.MODEL_SHA256}
        census = {"policies": [entry], "assets": {compact.ASSET: asset}}
        asset["pins"] = {"archive": compact.MODEL_SHA256}
        compact.validate_asset(census, "v8/worlds-8")
        for pins in ({}, {"archive": compact.MODEL_SHA256, "other": "wrong"}):
            asset["pins"] = pins
            with self.assertRaisesRegex(ValueError, "unverified"):
                compact.validate_asset(census, "v8/worlds-8")

    def test_matching_filename_does_not_certify_the_loaded_parameters(self):
        model = object.__new__(policy.Player)
        model.lib = SimpleNamespace(_name=str(compact.PLAYER))
        model.params = b"wrong"
        with self.assertRaisesRegex(ValueError, "wrong loaded"):
            compact.check_model(model)
