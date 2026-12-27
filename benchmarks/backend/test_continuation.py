"""PP45 continuation controls without NumPy, native libraries or model files."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from compact import nine, quick
from pp45.engine import State
from pp45.player import View

from benchmarks.backend import continuation as replay
from benchmarks.backend.test_ranking import Control
from benchmarks.backend.uniform import Uniform


class Model:
    def infer(self, view):
        return [0.0, 0.5], {}, None


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.view = View.from_state(State(((3, 5), (6, 7))))
        self.hands = ((4, 6), (4, 7), (7, 9))
        self.rows = {1: ([-2, 2, 0], [-1, 1, -1]), 0: ([1, 1, 2], [1, 1, 1])}
        self.model = Model()
        self.roller = object.__new__(nine.Continuation)
        self.original = replay.Probe()
        self.candidate = replay.Probe(Uniform(Control()))

    def decide(self, probe, worlds=8):
        with (
            patch.object(quick, "network", return_value=self.model),
            patch.object(quick, "sample_hands", return_value=self.hands),
            patch.object(quick, "fast", return_value=self.roller),
            patch.object(nine.Continuation, "infer", return_value=([0.0, 0.1], self.rows, None)),
            probe.instrument(quick, self.model, self.roller),
        ):
            return quick.decide(self.view, worlds=worlds)

    def test_real_quick_uses_shortlist_indices_and_actual_sample_width(self):
        self.assertEqual(self.decide(self.original), 1)
        self.assertEqual(self.decide(self.candidate), 1)
        self.candidate.verify(self.original)
        self.assertEqual(self.candidate.sums, [4, 3, 0, -1])
        self.assertEqual(list(self.candidate.cpu.layouts), [(2, 3, 2)])

    def test_equal_sums_do_not_hide_changed_losing_rows_or_world_order(self):
        self.decide(self.original)
        self.rows[1] = ([2, -2, 0], [-1, 1, -1])
        self.decide(self.candidate)
        self.assertEqual(self.candidate.sums, self.original.sums)
        with self.assertRaisesRegex(ValueError, "raw trace"):
            self.candidate.verify(self.original)

    def test_network_only_does_not_construct_a_layout(self):
        for probe in (self.original, self.candidate):
            self.assertEqual(self.decide(probe, worlds=0), 1)
            self.assertIsNotNone(probe.network)
            self.assertIsNone(probe.raw)
        self.candidate.verify(self.original)
        self.assertFalse(self.candidate.cpu.layouts)

    def test_only_identity_matched_sums_without_start_are_redirected(self):
        probe = self.candidate
        result = ([0.0, 0.1], self.rows, None)
        self.assertIs(probe.capture(self.view, self.hands, 2, result), result)
        pts = self.rows[0][0]
        self.assertEqual(probe.reduce(pts.copy()), 4)
        self.assertEqual(probe.reduce([0.25, 0.5]), 0.75)
        self.assertEqual(probe.reduce(x * 0.25 for x in pts), 1.0)
        self.assertEqual(probe.reduce(pts, 2), 6)
        self.assertEqual(probe.reduce(pts, start=1), 5)
        self.assertFalse(probe.cpu.layouts)
        with self.assertRaisesRegex(ValueError, "sum order"):
            probe.reduce(self.rows[1][0])

    def test_ragged_noninteger_or_aliased_rows_fail_before_dispatch(self):
        alias = [1, 1, 1]
        for pair in (
            ([1, 2], alias),
            ([1, 1, 2.0], alias),
            ([True, 2, 3], alias),
            ([-101, 2, 3], alias),
            ((1, 1, 1), alias),
            (alias, [1, 0, -1]),
            (alias, alias),
        ):
            self.rows[1] = pair
            cpu = Mock()
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "continuation"):
                self.decide(replay.Probe(cpu))
            cpu.solve_batch.assert_not_called()

    def test_missing_sum_wrong_denominator_or_changed_nonwinner_fails(self):
        self.decide(self.original)
        self.decide(self.candidate)
        self.candidate.sums.pop()
        with self.assertRaisesRegex(ValueError, "integer sum"):
            self.candidate.verify(self.original)
        for width, values in ((8, (4, 0)), (3, (4,)), (3, (4, 0.0)), (3, (4, 1))):
            cpu = Mock()
            cpu.solve_batch.return_value = [
                SimpleNamespace(denominator=width, numerators=values),
                SimpleNamespace(denominator=3, numerators=(3, -1)),
            ]
            probe = replay.Probe(cpu)
            with self.subTest(width=width, values=values), self.assertRaises(ValueError):
                self.assertEqual(self.decide(probe), 1)
                probe.verify(self.original)

    def test_restore_all_bindings_even_on_an_unexpected_model(self):
        predict, infer = Model.infer, nine.Continuation.infer
        with (
            self.assertRaisesRegex(ValueError, "unexpected continuation"),
            self.candidate.instrument(quick, self.model, None),
        ):
            self.roller.infer(self.view, self.hands, 2)
        self.assertIs(nine.Continuation.infer, infer)
        self.assertIs(Model.infer, predict)
        self.assertNotIn("sum", vars(quick))


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name).resolve() / "source"
        self.folder = self.source.parent / "staged"
        self.path = replay.PP + "v10_data/round2/M-deep/weights.npz"
        self.cfg = {
            "model": "M-deep",
            "mode": "time",
            "path": self.path.removeprefix(replay.PP),
            "sha256": sha256(b"test").hexdigest(),
        }
        self.assets = {}
        self.write(replay.SPEC, json.dumps({"M-deep": self.cfg}).encode())
        self.write(self.path, b"test")
        self.write(replay.SMALL, b"small")
        self.row = {
            "id": "pp45/v10/M-deep",
            "entrypoint": replay.PP + "v10/player.py:choose",
            "external": [],
            "assets": list(self.assets),
        }

    def write(self, path, data):
        source = self.source / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
        pins = {replay.PP + "SHA256SUMS.json": sha256(data).hexdigest()}
        if path.endswith(".npz"):
            pins["manifests/assets.json"] = sha256(data).hexdigest()
        self.assets[path] = {"integrity": "missing", "pins": pins}

    def stage(self):
        census = {"policies": [self.row], "assets": self.assets}
        return replay.stage(census, "v10/M-deep", self.source, self.folder)

    def test_stage_only_verified_manifest_members(self):
        (self.source / "v10.py").write_bytes(b"ignored")
        hashes, sources = self.stage()
        self.assertEqual(set(hashes), set(self.assets))
        self.assertFalse((self.folder / "v10.py").exists())
        for path in hashes:
            self.assertEqual((self.folder / path).read_bytes(), sources[path].read_bytes())
            self.assertFalse((self.folder / path).samefile(sources[path]))

    def test_mismatch_cannot_be_hidden_by_a_second_copy(self):
        self.assets[self.path]["integrity"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.stage()
        self.assets[self.path]["integrity"] = "missing"
        (self.source / self.path).write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.stage()

    def test_reject_indirect_model_paths_and_conflicting_pins(self):
        self.cfg["path"] = "../elsewhere"
        self.write(replay.SPEC, json.dumps({"M-deep": self.cfg}).encode())
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.stage()
        self.assets[self.path]["pins"]["manifests/assets.json"] = "other"
        with self.assertRaisesRegex(ValueError, "pins"):
            self.stage()
