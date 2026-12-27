import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.backend import initiative


class InitiativeTests(unittest.TestCase):
    def test_reject_model_before_loading(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "weights"):
                initiative.load(path)

    def test_detect_invisible_difference_including_signed_zero(self):
        baseline = (0, "state", [((1, 2), 0.0, 123)], 456)
        initiative.verify(baseline, (0, "state", [((1, 2), 0.0, 501)], 900))
        for bad in (
            (0, "state", [((1, 2), -0.0, 123)], 456),
            (0, "state", [((2, 1), 0.0, 123)], 456),
            (1, "state", baseline[2], 456),
            (0, "other", baseline[2], 456),
            (0, "state", [], 456),
        ):
            with self.assertRaises(ValueError):
                initiative.verify(baseline, bad)
