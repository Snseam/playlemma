import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from benchmarks.backend.coverage import RESULTS, summary


class EvidenceTests(unittest.TestCase):
    def test_all_registrations_have_an_explicit_disposition(self):
        report = summary()
        self.assertEqual(sum(report["counts"].values()), report["total"])
        self.assertEqual(report["production_replacements"], 0)
        self.assertEqual(report["counts"]["compact_replay"], 2)
        self.assertEqual(report["policies"]["pp45/v12/pure"]["status"], "unchanged")
        self.assertGreater(report["counts"]["untested"], 0)

    def test_downgrade_cannot_count_as_a_replacement(self):
        with TemporaryDirectory() as tmp:
            name = "ddz-v4-92001001.json"
            trial = json.loads((RESULTS / name).read_bytes())
            trial["fallbacks"] = 1
            (Path(tmp) / name).write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError, "ddz-v4"):
                summary(Path(tmp))

    def test_phase2_timing_cannot_use_a_shortened_batch(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "value.json"
            data = json.loads(path.read_bytes())
            data["trials"][0]["candidate"]["timing"]["samples_ns"].pop()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "phase2"):
                summary(folder)

    def test_unverified_development_weights_do_not_count(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "history.json"
            data = json.loads(path.read_bytes())
            data["players"][0]["assets"] = {}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "v11"):
                summary(folder)
