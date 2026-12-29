"""V14 report checks run even without weights, NumPy and native libraries."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import v14_inputs, v14_trial
from benchmarks.backend.doudizhu import timing
from benchmarks.backend.inventory import PP


def report():
    return json.loads((v14_trial.RESULTS / "pp45-v14-trial.json").read_bytes())


class TrialTests(unittest.TestCase):
    def test_both_paths_need_two_passes_per_batch(self):
        data = report()
        self.assertEqual(
            v14_trial.joint(data, archived=True), dict.fromkeys(v14_trial.CASES, "retain_original")
        )
        for i, row in enumerate(data["workers"]):
            if row["side"] == "candidate" and row["result"]["case"] == "dev6":
                samples = list(range(i + 1, i + 1 + len(row["timing"]["samples_ns"])))
                row.update(setup_ns=1, timing=timing(samples))
        self.assertEqual(
            v14_trial.joint(data, archived=True),
            {"dev6": "local_trial", "dev6-packed": "retain_original"},
        )
        row = data["workers"][-2]
        row["setup_ns"] = row["elapsed_ns"] - row["timing"]["total_ns"]
        self.assertEqual(v14_trial.joint(data, archived=True)["dev6"], "retain_original")

    def test_reject_wrong_scores_sampling_branches_and_work(self):
        for name in ("root", "worlds", "matrices", "posterior", "branches"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                data = report()
                data["workers"][16]["result"]["audit"]["sha256"][name] = "0" * 64
                v14_trial.joint(data, archived=True)
        for key in ("copies", "exact_cells", "full", "stop", "scores"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = report()
                data["workers"][12]["result"]["audit"]["counts"][key] += 1
                v14_trial.joint(data, archived=True)

    def test_reject_partial_runs_or_mixed_builds(self):
        for index, change in (
            (0, lambda r: r["originals"].popitem()),
            (1, lambda r: r["result"]["games"].pop()),
            (13, lambda r: r.update(fallbacks=1)),
            (15, lambda r: r.update(library="a" * 64)),
            (18, lambda r: r.update(calls=1)),
            (19, lambda r: r.update(fallbacks=0)),
            (21, lambda r: r.update(peak_rss_bytes=512 * 2**20 + 1)),
            (22, lambda r: r.update(elapsed_ns=120 * 10**9 + 1)),
            (23, lambda r: r["timing"].update(p99_ns=1)),
            (24, lambda r: r.update(calls=True)),
            (27, lambda r: r["timing"]["samples_ns"].pop()),
            (35, lambda r: r["result"].update(rollouts=0)),
        ):
            with self.subTest(index=index), self.assertRaises(ValueError):
                data = report()
                change(data["workers"][index])
                v14_trial.joint(data, archived=True)

    def test_reject_duplicate_samples_or_reordered_processes(self):
        for edit in ("duplicate", "swap", "source", "missing"):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                data = report()
                rows = data["workers"]
                if edit == "duplicate":
                    rows[-1] = rows[22]
                elif edit == "swap":
                    rows[-1], rows[-2] = rows[-2], rows[-1]
                elif edit == "source":
                    data["sources"].popitem()
                else:
                    rows.pop()
                v14_trial.joint(data, archived=True)


class StagingTests(unittest.TestCase):
    def test_validate_all_before_copy_and_never_overwrite(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            src, dst = base / "assets", base / "app"
            (src / PP).mkdir(parents=True)
            dst.mkdir()
            pins = {PP + f"input{i}.json": sha256(b"ok").hexdigest() for i in range(2)}
            a, b = pins
            (src / a).write_bytes(b"ok")
            (src / b).write_bytes(b"invalid")
            with (
                patch.object(v14_inputs, "ROOT", dst),
                patch.object(v14_inputs, "baseline", return_value=(pins, {})),
            ):
                with self.assertRaises(ValueError):
                    v14_inputs.stage(src)
                self.assertFalse((dst / a).exists())
                (src / b).write_bytes(b"ok")
                self.assertEqual(v14_inputs.stage(src), 2)
                self.assertEqual(v14_inputs.stage(src), 0)
                (dst / b).write_bytes(b"keep")
                with self.assertRaises(ValueError):
                    v14_inputs.stage(src)
                self.assertEqual((dst / b).read_bytes(), b"keep")
                (dst / b).unlink()
                (dst / b).symlink_to(src / b)
                with self.assertRaises(ValueError):
                    v14_inputs.stage(src)
