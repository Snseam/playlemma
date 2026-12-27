"""Offline regression tests. Require neither an inference package nor weights."""

import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend import danzero_trial as trial
from benchmarks.backend.coverage import RESULTS, summary


class DanZeroTrialTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((RESULTS / "danzero-trial.json").read_bytes())
        self.games = json.loads((RESULTS / "danzero.json").read_bytes())["trials"][0]["games"]

    def evaluate(self):
        return trial.summarize(
            self.report["audit"], self.report["pairs"], self.games, self.report["wall_ns"]
        )

    def test_reject_altered_nonwinning_cell_even_for_signed_zero(self):
        def layer(width, word):
            return SimpleNamespace(
                shape=(2, width),
                dtype=SimpleNamespace(str="<f4"),
                tobytes=lambda: word * (width * 2),
            )

        layers = [layer(w, bytes(4)) for w in (512, 512, 512, 512, 512, 1)]
        for i, width in [(1, 512), (5, 1)]:
            changed = layers.copy()
            changed[i] = layer(width, bytes.fromhex("00000080"))
            with self.assertRaisesRegex(ValueError, "layer bit"):
                trial.check_layers(layers, changed, 2)
        with self.assertRaises(ValueError):
            trial.check_layers(layers, layers[:-1], 2)

    def test_profile_cannot_drop_a_call_or_lose_previous_control(self):
        self.games[0]["trace_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "fifth round"):
            self.evaluate()
        self.setUp()
        self.report["audit"]["profile"]["stages"]["network"]["samples_ns"].pop()
        with self.assertRaisesRegex(ValueError, "timing"):
            self.evaluate()

    def test_both_blocks_and_preflight_must_match(self):
        cases = (
            lambda r: r["pairs"].pop(),
            lambda r: r["pairs"][1].reverse(),
            lambda r: r["pairs"][0][1]["games"][2].update(trace_sha256="f" * 64),
            lambda r: r["audit"]["blocks"][1].pop(),
            lambda r: r["audit"]["review"][0].update(scores=[0] * 4),
            lambda r: r["pairs"][1][0].update(backend_sha256="f" * 64),
            lambda r: r["pairs"][0][0].update(model_sha256="f" * 64),
            lambda r: r["pairs"][1][0].update(elapsed_ns=181 * 10**9),
            lambda r: r["pairs"][0][1]["timing"]["samples_ns"].pop(),
        )
        for case in cases:
            self.setUp()
            case(self.report)
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.evaluate()

    def test_setup_and_slow_tail_each_block_promotion(self):
        for pair in self.report["pairs"]:
            for row in pair:
                ns = row["timing"]["samples_ns"]
                cost = 1000 if row["side"] == "original" else 900
                row.update(setup_ns=cost, timing=trial.timing([cost] * len(ns)))
        self.assertEqual(self.evaluate()["decision"], "local_trial")
        row = self.report["pairs"][1][0]
        row["setup_ns"] += 1
        self.assertEqual(self.evaluate()["decision"], "retain_original")
        row["setup_ns"] -= 1
        row["peak_rss_bytes"] = trial.LIMIT + 1
        self.assertEqual(self.evaluate()["decision"], "retain_original")
        row["peak_rss_bytes"] = trial.LIMIT
        count = len(row["timing"]["samples_ns"])
        row["timing"] = trial.timing([10] * (count - 20) + [1101] * 20)
        result = self.evaluate()
        self.assertLess(result["ratios"][1]["total_ratio"], 0.9)
        self.assertEqual(result["decision"], "retain_original")

    def test_shared_budget_includes_process_startup(self):
        for pair in self.report["pairs"]:
            for row in pair:
                row["elapsed_ns"] = 50 * 10**9
        self.report["wall_ns"] = 180 * 10**9
        with self.assertRaisesRegex(ValueError, "total trial budget"):
            self.evaluate()
        self.setUp()
        self.report["wall_ns"] = 180 * 10**9 + 1
        with self.assertRaisesRegex(ValueError, "total trial budget"):
            self.evaluate()

    def test_worker_errors_redact_paths(self):
        for exc in (
            trial.subprocess.CalledProcessError(1, ["private_dir"]),
            trial.subprocess.TimeoutExpired(["private_dir"], 1),
        ):
            with (
                patch.object(trial.subprocess, "check_output", side_effect=exc),
                self.assertRaises(RuntimeError) as caught,
            ):
                trial.run(Path("private_dir"))
            self.assertNotIn("private_dir", str(caught.exception))

    def test_unexpected_report_fields_fail(self):
        for obj in (self.report["pairs"][0][0], self.report["audit"]["profile"]):
            obj["private_path"] = "private_dir"
            with self.assertRaisesRegex(ValueError, "unexpected"):
                self.evaluate()
            del obj["private_path"]

    def test_split_must_show_different_words(self):
        witness = self.report["audit"]["split_counterexample"]
        witness["split_hex"] = witness["original_hex"]
        with self.assertRaisesRegex(ValueError, "counterexample"):
            self.evaluate()

    def test_even_coordinated_edits_to_hidden_layers_fail(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            for filename in ("danzero-trial.json", "danzero-repeat.json"):
                path = folder / filename
                d = json.loads(path.read_bytes())
                d["audit"]["blocks"][0][0]["layers_sha256"] = "1" * 64
                path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, "audit drift"):
                summary(folder)
