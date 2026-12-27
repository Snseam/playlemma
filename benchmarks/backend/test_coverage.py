import json
import unittest
from pathlib import Path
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
