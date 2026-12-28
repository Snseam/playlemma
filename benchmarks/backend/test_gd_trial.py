"""Recompute all trial decisions without NumPy, private headers or weights."""

import json
import unittest

from benchmarks.backend import gd_trial as trial
from benchmarks.backend.coverage import RESULTS


def reports():
    return [
        json.loads((RESULTS / name).read_bytes()) for name in ("gd-trial.json", "gd-repeat.json")
    ]


class ActionTrials(unittest.TestCase):
    def test_two_orders_one_set_of_games(self):
        data = reports()
        self.assertEqual(trial.joint(data), {"moves": "retain_original", "rows": "local_trial"})
        self.assertEqual(data[0]["audit"]["games"], data[1]["audit"]["games"])
        for invalid in (data[:1], data[::-1], data * 2, [data[0]] * 2):
            with self.assertRaises(ValueError):
                trial.joint(invalid)

    def test_joint_requires_both_repeats(self):
        data = reports()
        changed = data[1]
        candidate = changed["blocks"][0][-1]
        # A slower setup is charged even when the distribution of steps is identical.
        delay = 500_000_000
        candidate["setup_ns"] += delay
        candidate["elapsed_ns"] += delay
        changed["wall_ns"] += delay
        with self.assertRaises(ValueError):
            trial.joint(data)
        changed["decisions"]["rows"] = "retain_original"
        self.assertEqual(trial.joint(data)["rows"], "retain_original")

    def test_integer_gate_boundaries(self):
        def gate(move, row):
            return trial.evaluate({"original": (1000, 100), "moves": move, "rows": row})

        self.assertTrue(gate((900, 110), (899, 110))["moves"])
        for slow in ((901, 110), (900, 111)):
            self.assertFalse(gate(slow, (899, 110))["moves"])
        self.assertTrue(gate((901, 100), (900, 110))["rows"])
        for control, slow in (
            ((901, 110), (900, 111)),
            ((902, 110), (901, 100)),
            ((900, 100), (900, 100)),
            ((910, 90), (899, 100)),
        ):
            self.assertFalse(gate(control, slow)["rows"])

    def test_invalid_execution_evidence(self):
        for field, value in (
            ("move_calls", 0),
            ("row_calls", 0),
            ("fallbacks", 1),
            ("fallbacks", False),
            ("setup_ns", 0),
            ("peak_rss_bytes", trial.LIMIT + 1),
            ("side", "moves"),
            ("first", trial.FIRST[1]),
            ("library_sha256", "a" * 64),
            ("model_sha256", "b" * 64),
            ("traces", []),
            ("extra", 1),
        ):
            with self.subTest(field=field):
                data = reports()
                data[0]["blocks"][0][2][field] = value
                with self.assertRaises(ValueError):
                    trial.joint(data)

    def test_reject_silent_drift(self):
        for field in ("moves_sha256", "features_sha256", "q_sha256", "trace_sha256"):
            with self.subTest(field=field):
                data = reports()
                for record in data:
                    record["audit"]["games"][-1][field] = "a" * 64
                with self.assertRaisesRegex(ValueError, "control game"):
                    trial.joint(data)
        data = reports()
        data[1]["blocks"][0][0]["timing"]["samples_ns"].pop()
        with self.assertRaises(ValueError):
            trial.joint(data)
        data = reports()
        data[1]["wall_ns"] = trial.TIMEOUT * 10**9 + 1
        with self.assertRaises(ValueError):
            trial.joint(data)
