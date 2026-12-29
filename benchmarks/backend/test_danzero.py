"""Synthetic DanZero checks. No NumPy, model, native library or external cache."""

import struct
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.backend import danzero as dz
from benchmarks.backend.test_ranking import Control


class Scores(list):
    """Stand in for the last float32 column in the real adapter's __call__."""

    dtype = SimpleNamespace(str="<f4")

    @property
    def shape(self):
        return len(self), 1

    def view(self, cls):
        return cls(self)

    def __matmul__(self, weight):
        return self

    def __add__(self, bias):
        return type(bias)(self)

    def tobytes(self):
        return struct.pack(f"<{len(self)}f", *self)

    def ravel(self):
        return self

    def tolist(self):
        return list(self)

    def argmax(self):
        return self.index(max(self))


def fixture(*scores):
    model = dz.external.DanZero.__new__(dz.external.DanZero)
    model.np = SimpleNamespace(ndarray=Scores)
    model.features = Mock(return_value=Scores(scores))
    model.layers = [(None, Scores())]
    return model


class DanZeroTests(unittest.TestCase):
    def setUp(self):
        self.backend = dz.Uniform(Control())
        self.chooser = dz.Chooser(self.backend)

    def test_only_authenticated_bytes_reach_temporary_adapter(self):
        data = b"opaque fixture"
        digest = sha256(data).hexdigest()
        groups, pins = dz.external_audit.declarations()
        self.assertEqual(groups["DanZero DMC"]["required"], [dz.ASSET])
        expected = pins[dz.ASSET]
        self.assertEqual(len(expected), 2)
        self.assertEqual(set(expected.values()), {dz.external.FILES[dz.CHECKPOINT][1]})
        with (
            TemporaryDirectory() as tmp,
            patch.dict(dz.external.FILES, {dz.CHECKPOINT: ("unused", digest)}),
            patch.object(dz.external_audit, "declarations", return_value=(groups, pins)),
            patch.object(dz.external, "DanZero") as constructor,
        ):
            root = Path(tmp).resolve()
            source = root / dz.ASSET
            source.parent.mkdir(parents=True)
            source.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "pins"):
                dz.load(root)
            pins[dz.ASSET] = dict.fromkeys(expected, digest)
            source.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest"):
                dz.load(root)
            source.rename(root / "other")
            source.symlink_to(root / "other")
            with self.assertRaises(ValueError):
                dz.load(root)
            constructor.assert_not_called()
            source.unlink()
            source.write_bytes(data)

            def inspect():
                staged = dz.external.verified(dz.CHECKPOINT)
                self.assertFalse(staged.is_relative_to(root))
                self.assertEqual(staged.read_bytes(), data)
                self.assertEqual(list(staged.parent.iterdir()), [staged])
                return staged

            constructor.side_effect = inspect
            staged, hashes = dz.load(root)
            self.assertFalse(staged.exists())
            self.assertEqual(hashes, {dz.ASSET: digest})
            self.assertEqual(source.read_bytes(), data)

    def test_no_code_or_library_from_asset_tree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(sys, "path", [tmp]), self.assertRaisesRegex(ValueError, "import"):
                dz.run(root, None)
            with self.assertRaisesRegex(ValueError, "library"):
                dz.run(root, root)
            with (
                patch.object(dz, "gettempdir", return_value=tmp),
                self.assertRaisesRegex(ValueError, "temp root"),
            ):
                dz.load(root)

    def test_first_maximum_guard_and_forced_move(self):
        model = fixture(-1.0, -0.0, 0.0)
        obs = SimpleNamespace(seat=2, moves=(0, 1, 2), order=(0, 1), counts=(0, 0, 3, 2))
        state = SimpleNamespace(observe=lambda: obs, play=lambda i: i)
        baseline = dz.Player(model, False)
        candidate = dz.Player(model, False, self.chooser)
        self.assertEqual(baseline.step(state), candidate.step(state))
        self.assertEqual((candidate.proposal, self.chooser.ties), (1, 1))
        certificate = SimpleNamespace(values=(-1, 1, 2), best=(2,))
        with patch("research.guandan.guard.solve", return_value=certificate) as solve:
            guarded = dz.Player(model, True, self.chooser)
            self.assertEqual(guarded.step(state)[1:], (1, 2, 2))
            self.assertTrue(guarded.guard_eligible)
            solve.assert_called_once_with(obs, max_cards=8, max_nodes=float("inf"))
        obs.moves = (0,)
        self.assertEqual(candidate.step(state), (None, 0, 0, 0))
        self.assertEqual((self.chooser.calls, self.chooser.cells), (2, 6))
        self.assertEqual(model.features.call_count, 3)
        self.assertIs(type(model.layers[-1][1]), Scores)

    def test_missing_nonfinite_or_skipped_ranking_fails(self):
        state = SimpleNamespace(observe=lambda: SimpleNamespace(moves=(0, 1)))
        for scores in ((0.0,), (0.0, float("nan")), (float("inf"), 0.0)):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                dz.Player(fixture(*scores), False, self.chooser).step(state)
        player = dz.Player(fixture(), False, self.chooser)
        player.actor = lambda obs: 0
        with self.assertRaisesRegex(ValueError, "missing"):
            player.step(state)
        self.assertEqual(self.chooser.calls, 0)

    def test_losing_signed_zero_change_fails_despite_identical_action(self):
        model = fixture()
        width = len(dz.deal(dz.FIRST).actions())
        model.features.side_effect = [Scores([1.0] + [x] * (width - 1)) for x in (0.0, -0.0)]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            dz.compare(dz.CASES[0], model, {}, self.backend, sys.maxsize)
        with self.assertRaisesRegex(ValueError, "replay limit"):
            dz.compare(dz.CASES[1], model, {}, self.backend, 0)
