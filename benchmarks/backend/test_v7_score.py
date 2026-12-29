"""Causal and negative controls for the offline V7 shortlist."""

import ctypes as ct
import json
import math
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from arena.pp45_match import View, deal
from benchmarks.backend import v7_build, v7_trial
from benchmarks.backend.v7_score import ROOT, Shortlist

# isort: split
from challenge.agent import Agent
from challenge.student import Student
from pp45.belief import sample_hands

LIBRARY = os.getenv("PP45_V7_LIBRARY")


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.actor = object.__new__(Agent)
        self.original = Mock()
        self.actor.lib = SimpleNamespace(score_samples=self.original)
        self.actor.params = (ct.c_float * 59649)()
        self.pin = sha256(bytes(self.actor.params)).hexdigest()
        self.view = View.from_state(deal(v7_trial.NEW[0]))
        current = patch.object(Student, "current", self.actor, create=True)
        current.start()
        self.addCleanup(current.stop)

    def test_unavailable_or_wrong_symbol_preserves_original(self):
        with patch("ctypes.CDLL", return_value=object()):
            for library in (None, __file__, __file__ + ".missing"):
                adapter = Shortlist(self.actor, self.pin, library)
                with adapter.active():
                    self.actor.infer(self.view, (), 8)
                self.assertIs(self.actor.lib.score_samples, self.original)
                self.assertEqual((adapter.calls, adapter.fallbacks), (0, 1))
        self.assertEqual(self.original.call_count, 3)

    def test_wrong_model_and_nested_instance(self):
        with self.assertRaises(ValueError):
            Shortlist(self.actor, "0" * 64, None)
        for cap in (-1, True, 4097, 2.0):
            with self.assertRaises(ValueError):
                Shortlist(self.actor, self.pin, None, cap)
        adapter = Shortlist(self.actor, self.pin, None)
        with adapter.active():
            with self.assertRaisesRegex(ValueError, "already bound"), adapter.active():
                self.fail("nested")
            self.actor.params = (ct.c_float * 59649)()
            with self.assertRaisesRegex(ValueError, "model changed"):
                self.actor.infer(self.view, (), 8)
        self.original.assert_not_called()

    def test_incomplete_or_wrong_native_order_is_fatal(self):
        adapter = Shortlist(self.actor, self.pin, None)
        adapter.bind = Mock(return_value=1)
        adapter.root = None
        for n in (-1, len(self.view.actions) - 1, len(self.view.actions)):
            adapter.native = Mock(return_value=n)
            with self.assertRaises(ValueError), adapter.active():
                self.actor.infer(self.view, ((3,),), 8)
            self.assertIs(self.actor.lib.score_samples, self.original)
        self.original.assert_not_called()
        self.assertEqual((adapter.calls, adapter.fallbacks), (0, 0))

    def test_build_requires_exact_sources(self):
        with (
            patch.object(v7_build, "PINS", {"student.cpp": "0" * 64}),
            self.assertRaises(ValueError),
        ):
            v7_build.bridge()


@unittest.skipUnless(LIBRARY, "set PP45_V7_LIBRARY and build challenge first")
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.view = View.from_state(deal(v7_trial.NEW[0]))
        self.hands = sample_hands(self.view.hand, self.view.opp_n, (), self.view.seat, 4)
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / "zeros.bin"
            raw = bytes(59649 * 4)
            weights.write_bytes(raw)
            self.actor = Agent(weights)
            self.pin = sha256(raw).hexdigest()
        self.adapter = Shortlist(self.actor, self.pin, LIBRARY)
        self.assertIsNotNone(self.adapter.native)

    def test_changing_only_root_changes_the_actual_rollout_rows(self):
        n = len(self.view.actions)
        self.assertGreater(n, 8)
        # The original engine supplies an independent continuation for every move.
        _, all_rows, _ = self.actor.infer(self.view, self.hands, n)
        with self.adapter.active():
            tied, rows, _ = self.actor.infer(self.view, self.hands, 8)
            self.assertEqual(tied, [0.0] * n)
            self.assertEqual(list(rows), list(range(8)))
            # Promote an excluded action and demote the old eighth in a stable tie.
            forced = [0.0] * (n - 1) + [1.0]
            it = iter(forced)
            self.adapter.root = ROOT(lambda _x, _w: next(it))
            q, rows, _ = self.actor.infer(self.view, self.hands, 8)
        self.assertEqual(q, forced)
        self.assertEqual(list(rows), [n - 1, *range(7)])
        self.assertNotEqual(all_rows[n - 1], all_rows[7])
        self.assertEqual(rows, {i: all_rows[i] for i in [n - 1, *range(7)]})
        self.assertEqual(
            (self.adapter.calls, self.adapter.scores, self.adapter.fallbacks), (2, 2 * n, 0)
        )

    def test_nonfinite_partial_batch_never_returns(self):
        original = self.actor.lib.score_samples
        for bad in (math.inf, math.nan):
            it = iter([0.0, bad])
            self.adapter.root = ROOT(lambda _x, _w, it=it: next(it))
            with self.assertRaisesRegex(ValueError, "incomplete"), self.adapter.active():
                self.actor.infer(self.view, self.hands, 8)
            self.assertIs(self.actor.lib.score_samples, original)
        self.assertEqual((self.adapter.calls, self.adapter.fallbacks), (0, 0))

    def test_native_fallback_returns_complete_original_batch(self):
        for top, hands, features, limit in (
            (8, self.hands, False, 1),
            (7, self.hands, False, 4096),
            (8, (), False, 4096),
            (8, self.hands, True, 4096),
        ):
            expected = self.actor.infer(self.view, hands, top, features)
            self.adapter.capacity = limit
            with self.adapter.active():
                actual = self.actor.infer(self.view, hands, top, features)
            self.assertEqual(actual[:2], expected[:2])
            if features:
                self.assertEqual(bytes(actual[2]), bytes(expected[2]))
        self.assertEqual((self.adapter.calls, self.adapter.fallbacks), (0, 4))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).with_name("results")
        self.reports = [
            json.loads((folder / f"pp45-v7-{name}.json").read_bytes())
            for name in ("trial", "repeat")
        ]

    def test_both_attempts_required_in_order(self):
        reports = self.reports
        self.assertEqual(v7_trial.joint(reports), "retain_original")
        for bad in (reports[:1], reports[::-1], reports * 2):
            with self.assertRaises(ValueError):
                v7_trial.joint(bad)

    def test_reject_different_selection_cost_and_counters(self):
        r = self.reports[1]
        audit, row = r["audits"][0], r["trials"][1]
        for obj, key, bad in (
            (audit["reference"], "posterior", audit["calls"]),
            (audit["reference"], "rollout_cells", 0),
            (audit["reference"], "trace_sha256", "a" * 64),
            (row, "action_sha256", "a" * 64),
            (row, "scores", False),
            (row, "fallbacks", 1),
            (row, "setup_ns", 0),
            (row["timing"], "p99_ns", 1),
            (r, "wall_ns", 1),
            (r, "decision", "local_trial"),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                v7_trial.joint(self.reports)
