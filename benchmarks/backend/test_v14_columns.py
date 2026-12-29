"""Check the offline adapter and recorded V14 experiments without loading any models."""

import ctypes as ct
import json
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.backend import v14_column_trial as trial
from benchmarks.backend import v14_columns as columns
from benchmarks.backend.doudizhu import timing


class BoundaryTests(unittest.TestCase):
    def test_native_inputs_and_result_planes(self):
        calls = []

        def run(*args):
            worlds, n, p, s = args[7:]
            calls.append((worlds[0], worlds[n - 1], n))
            p[:] = [worlds[0] // 2] * n + [10] * n
            s[:] = [1] * n + [-1] * n
            return 1

        def dispatch(rows, width, itemsize, left, right, valid):
            self.assertEqual((rows, width, itemsize), (4, 192, 4))
            a, b = left(0, 96), right(96, 96)
            both = b"".join(a[i : i + 384] + b[i : i + 384] for i in range(0, len(a), 384))
            self.assertTrue(valid(both))
            self.assertFalse(valid(both[:-4] + bytes(4)))
            self.assertFalse(valid(bytes(ct.c_int(111)) + both[4:]))
            return both

        obj = columns.Continuations(SimpleNamespace(run=dispatch), run, run, "pair")
        p, s = (ct.c_int * 384)(), (ct.c_int * 384)()
        h = (ct.c_uint64 * 192)(*range(192))
        self.assertEqual(obj(0, 0, 4, None, None, None, 2, h, 192, p, s), 1)
        self.assertEqual(calls, [(0, 95, 96), (96, 191, 96)])
        self.assertEqual(p[:], [0] * 96 + [48] * 96 + [10] * 192)
        self.assertEqual(s[:], [1] * 192 + [-1] * 192)
        self.assertEqual((obj.cells, obj.recomputed, obj.untouched), (384, 0, 0))

    def test_small_and_unplanned_shapes_use_original(self):
        target, other, session = Mock(return_value=1), Mock(), Mock()
        obj = columns.Continuations(session, target, other, "pair")
        for enemy, rows, width in (
            (1, 2, 16),
            (2, 5, 192),
            (3, 4, 193),
            (4, 2, 191),
            (5, 1, 192),
            (5, 7, 352),
        ):
            args = (0, 0, enemy, None, None, None, rows, None, width, None, None)
            self.assertEqual(obj(*args), 1)
            target.assert_called_with(*args)
        self.assertEqual(obj.untouched, 6)
        other.assert_not_called()
        session.run.assert_not_called()

    def test_failed_dispatch_replays_whole_segment_once(self):
        target = Mock(return_value=1)
        session = SimpleNamespace(run=Mock(return_value=None), bypassed=0)
        obj = columns.Continuations(session, target, Mock(), "pair")
        args = (0, 0, 4, None, None, None, 2, None, 192, None, None)
        self.assertEqual(obj(*args), 1)
        target.assert_called_once_with(*args)
        session.bypassed = 1
        self.assertEqual(obj(*args), 1)
        self.assertEqual((obj.recomputed, obj.cells, target.call_count), (1, 0, 2))

    def test_same_cache_refused_before_model_init(self):
        image = SimpleNamespace(_name=__file__, fast11_init=ct.c_void_p(17))
        actor = SimpleNamespace(roller=SimpleNamespace(lib=image))
        with (
            ExitStack() as stack,
            patch("ctypes.CDLL", return_value=image),
            self.assertRaisesRegex(ValueError, "shared cache"),
        ):
            columns.separate(actor, stack)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((trial.RESULTS / "pp45-v14-columns-trial.json").read_bytes())
        self.rows = self.report["workers"]

    def test_two_encodings_have_independent_gates(self):
        self.assertEqual(
            trial.joint(self.report, archived=True), dict.fromkeys(trial.CASES, "retain_original")
        )
        for index, item in enumerate(self.rows):
            row = item["row"]
            if row["result"]["case"] == "dev6" and item["mode"] == "pair":
                row["setup_ns"] = 1
                row["timing"] = timing(
                    list(range(index + 1, index + 1 + len(row["timing"]["samples_ns"])))
                )
                item.update(close_ns=1, cpu_ns=1)
        self.assertEqual(
            trial.joint(self.report, archived=True),
            {"dev6": "local_trial", "dev6-packed": "retain_original"},
        )
        solo = self.rows[-1]
        original = solo["row"]["setup_ns"] + solo["row"]["timing"]["total_ns"] + solo["close_ns"]
        for key, value in (("close_ns", original), ("cpu_ns", 2 * solo["cpu_ns"])):
            with patch.dict(self.rows[-2], {key: value}):
                self.assertEqual(trial.joint(self.report, archived=True)["dev6"], "retain_original")

    def test_hidden_fallback_and_incomplete_replication(self):
        for index, key, value in (
            (0, "replica", "0" * 64),
            (12, "cells", 0),
            (13, "splits", 1),
            (15, "untouched", 0),
            (18, "replica", None),
            (20, "failure", "right"),
            (22, "bypassed", 0),
            (26, "recomputed", True),
            (27, "cells", 1),
            (29, "failure", "matrix"),
            (31, "close_ns", False),
            (32, "cpu_ns", 0),
        ):
            with (
                self.subTest(index=index, key=key),
                patch.dict(self.rows[index], {key: value}),
                self.assertRaises(ValueError),
            ):
                trial.joint(self.report, archived=True)

    def test_one_card_audit_and_sample_counts(self):
        for i in (6, 14, 20):
            c = self.rows[i]["row"]["result"]["audit"]["counts"]
            self.assertEqual(c["singleton_cells"], 84)
            with patch.dict(c, {"singleton_cells": 0}), self.assertRaises(ValueError):
                trial.joint(self.report, archived=True)
        pins = self.rows[16]["row"]["result"]["audit"]["sha256"]
        for key in pins:
            with patch.dict(pins, {key: "a" * 64}), self.assertRaises(ValueError):
                trial.joint(self.report, archived=True)

    def test_duplicate_and_reordered_times_rejected(self):
        for field, value in (
            ("engine", "f" * 64),
            ("sources", {}),
            ("workers", self.rows[:-1]),
            ("workers", self.rows[:-2] + self.rows[-2:][::-1]),
        ):
            with patch.dict(self.report, {field: value}), self.assertRaises(ValueError):
                trial.joint(self.report, archived=True)
        self.rows[-1]["row"]["timing"] = self.rows[28]["row"]["timing"]
        with self.assertRaisesRegex(ValueError, "reused"):
            trial.joint(self.report, archived=True)
