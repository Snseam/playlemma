"""PP45 pure root contract, missing native paths and replay checks."""

import ctypes as ct
import json
import math
import os
import unittest
from hashlib import sha256
from unittest.mock import patch

from arena.pp45_match import View, deal
from benchmarks.backend import root_trial as trial
from benchmarks.backend.coverage import RESULTS
from benchmarks.backend.root_score import LIMIT, RootScore

# isort: split
# The arena import above adds the bundled PP45 project to sys.path.
from compact.policy import Player
from v11.policy import Root

LIBRARY = os.environ.get("PP45_ROOT_LIBRARY")


def bound(cls=Player, library=None, capacity=LIMIT):
    model = object.__new__(cls)
    model.params = (ct.c_float * 59649)()
    pin = sha256(bytes(model.params)).hexdigest()
    return model, RootScore(model, pin, library, capacity=capacity)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.view = View.from_state(deal(trial.FIRST[0]))

    def test_no_library_preserves_both_entrypoints(self):
        for cls, name in ((Root, "__call__"), (Player, "infer")):
            model, adapter = bound(cls)
            with patch.object(cls, name, return_value=42) as original:
                with adapter.active():
                    result = model(self.view) if cls is Root else model.infer(self.view)
                self.assertEqual(result, 42)
                self.assertIs(getattr(cls, name), original)
            self.assertEqual((adapter.calls, adapter.fallbacks), (0, 1))

    def test_unsupported_calls_are_forwarded_intact(self):
        model, adapter = bound()
        other, _ = bound()
        adapter.score = self.fail
        with patch.object(Player, "infer", autospec=True) as raw, adapter.active():
            model.infer(self.view, ((3,),), 4)
            raw.assert_called_with(model, self.view, ((3,),), 4, False)
            model.infer(self.view, features=True)
            raw.assert_called_with(model, self.view, (), 7, True)
            other.infer(self.view)
            raw.assert_called_with(other, self.view, (), 7, False)
            adapter.capacity = 1
            model.infer(self.view)
            raw.assert_called_with(model, self.view, (), 7, False)
        self.assertEqual((adapter.calls, adapter.scores, adapter.fallbacks), (0, 0, 4))

    def test_model_identity_and_capacity(self):
        model, adapter = bound()
        with self.assertRaises(ValueError):
            RootScore(model, "a" * 64, None)
        for bad in (True, -1, 1.0, LIMIT + 1):
            with self.assertRaises(ValueError):
                bound(capacity=bad)
        model.params = (ct.c_float * 59649)()
        with self.assertRaisesRegex(ValueError, "root changed"):
            adapter.predict(self.view)

    def test_restore_after_partial_output(self):
        model, adapter = bound()
        original = Player.infer
        adapter.score = lambda *args: len(self.view.actions) - 1
        with self.assertRaisesRegex(ValueError, "incomplete"), adapter.active():
            model.infer(self.view)
        self.assertIs(Player.infer, original)
        self.assertEqual((adapter.calls, adapter.fallbacks), (0, 0))

    def test_missing_symbol(self):
        with patch("ctypes.CDLL", return_value=object()):
            _, adapter = bound(library=__file__)
        self.assertIsNone(adapter.score)

    def test_capture_only_initialized_cell(self):
        def factory(enabled):
            if enabled:
                optional = "sample"
            root = 17

            def choose():
                return root if not enabled else optional

            return choose

        self.assertEqual(trial.captured(factory(False), "root"), 17)

    @unittest.skipUnless(LIBRARY, "set PP45_ROOT_LIBRARY to a trusted local build")
    def test_native_bias_ties_zero_worlds_and_limits(self):
        from dataclasses import replace

        for cls in (Player, Root):
            model, adapter = bound(cls, LIBRARY)
            self.assertIsNotNone(adapter.score)
            model.params[-1] = 0.25
            n = len(self.view.actions)
            with adapter.active():
                if cls is Player:
                    scores, rows, x = model.infer(self.view, (), 4)
                    self.assertIsNone(x)
                    self.assertEqual(list(rows.items()), [(i, ([], [])) for i in range(4)])
                else:
                    scores = model(self.view)
            self.assertEqual(scores, [0.25] * n)
            self.assertEqual((adapter.calls, adapter.scores), (1, n))
            with self.assertRaises(ValueError):
                adapter.predict(replace(self.view, opp_n=0))
            model.params[-1] = math.inf
            with self.assertRaises(ValueError):
                adapter.predict(self.view)
            self.assertEqual(adapter.calls, 1)


class EvidenceTests(unittest.TestCase):
    def test_two_attempts_required_and_retained(self):
        reports = [
            json.loads((RESULTS / ("pp45-root-" + name + ".json")).read_bytes())
            for name in ("trial", "repeat")
        ]
        self.assertEqual(trial.joint(reports), dict.fromkeys(trial.CASES, "retain_original"))
        for bad in (reports[:1], reports[::-1], reports + reports[:1]):
            with self.assertRaises(ValueError):
                trial.joint(bad)

    def test_counter_trace_order_and_timing_failures(self):
        r = json.loads((RESULTS / "pp45-root-trial.json").read_bytes())
        audit, row = r["audits"][0], r["trials"][1]
        for obj, key, bad in (
            (audit, "fallbacks", 1),
            (audit["reference"], "root", "f" * 64),
            (row, "calls", 0),
            (row, "scores", True),
            (row, "first", trial.FIRST[1]),
            (row, "trace_sha256", "0" * 64),
            (row, "elapsed_ns", 1),
            (row["timing"], "p99_ns", 1),
            (row, "setup_ns", -1),
            (r, "wall_ns", trial.TIMEOUT * 10**9 + 1),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                trial.summarize(1, r["audits"], r["trials"], r["wall_ns"])
