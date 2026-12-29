"""No checkpoints, native libraries or NumPy needed."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.backend import gd_policy as gd
from research.guandan.v9.ensemble import Player
from research.guandan.v9.policy import encode


class GDPolicyTests(unittest.TestCase):
    def test_missing_wrong_or_indirect_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = root / gd.GD / "v8/a1/actor-2000.bin"
            model.parent.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "unverified asset"):
                gd.validate(root)
            model.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "unverified asset"):
                gd.validate(root)
            model.rename(root / "other")
            model.symlink_to(root / "other")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                gd.validate(root)

    def test_reject_asset_tree_on_import_path(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(sys, "path", [tmp]),
            self.assertRaisesRegex(ValueError, "import path"),
        ):
            gd.run(Path(tmp), None, None)

    def test_only_integer_certificates_and_genuine_d0_results(self):
        cpu = Mock()
        for values in ((1, 1.0), (True, 2), (-3,), (1, 4)):
            with self.assertRaises(ValueError):
                gd.certificate_best(cpu, values, [])
        cpu.solve.assert_not_called()
        values = (-2, -1, -1)
        cpu.solve.return_value = SimpleNamespace(
            index=1, action="1", denominator=1, numerators=values
        )
        samples = []
        self.assertEqual(gd.certificate_best(cpu, values, samples), (1, 2))
        self.assertEqual(len(samples), 1)
        cpu.solve.assert_called_once_with(("0", "1", "2"), [1], [[-2], [-1], [-1]])
        cpu.solve.return_value.numerators = (-1, -1, -1)
        with self.assertRaisesRegex(ValueError, "D0"):
            gd.certificate_best(cpu, values, [])

    def test_step_rejects_wrong_tie_order_successor_and_extra_calls(self):
        state = gd.deal(gd.FIRST)
        original = gd.Step(0, state.play(0), [((1, 1), (0, 1))], 2, 100, [])
        candidate = replace(original, elapsed_ns=27, native_ns=[8])
        gd.verify(original, candidate)
        for bad in (
            replace(candidate, action=1),
            replace(candidate, after=state.play(1)),
            replace(candidate, evidence=[((1, 1), (1, 0))]),
            replace(candidate, native_ns=[]),
            replace(candidate, native_ns=[1, 2]),
        ):
            with self.assertRaises(ValueError):
                gd.verify(original, bad)

    def test_illegal_actions(self):
        for index in (True, -1, 99999):
            actor = Mock(return_value=index)
            with self.assertRaisesRegex(ValueError, "illegal"):
                gd.step(gd.deal(gd.FIRST), (actor, actor), "a1-400-actor")

    @staticmethod
    def ensemble(state):
        # Exercise Player.__call__, including native-to-referee action mapping.
        obj = Player.__new__(Player)
        buf = b"".join(encode(m) for m in state.actions()[:2])
        obj.first = SimpleNamespace(rank=Mock(return_value=(0, buf, [2.0, 0.0])))
        obj.second = SimpleNamespace(rank=Mock(return_value=(0, buf, [4.0, 0.0])))
        return obj

    def test_mean_losing_score_bits_and_head_order_checked(self):
        state = gd.deal(gd.FIRST)
        teams = (self.ensemble(state), self.ensemble(state))
        original = gd.step(state, teams, "mean-7")
        linear = Mock()
        linear.predict.return_value = [3.0, 0.0]
        gd.verify(original, gd.step(state, teams, "mean-7", linear=linear))
        linear.predict.return_value = [3.0, -0.0]
        candidate = gd.step(state, teams, "mean-7", linear=linear)
        self.assertEqual(original.action, candidate.action)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            gd.verify(original, candidate)
        for output in ([3.0], [3.0, float("nan")]):
            linear.predict.return_value = output
            with self.assertRaises(ValueError):
                gd.step(state, teams, "mean-7", linear=linear)
        teams[state.turn % 2].second.rank.return_value = (0, b"other", [4.0, 0.0])
        with self.assertRaisesRegex(ValueError, "head mismatch"):
            gd.step(state, teams, "mean-7", linear=linear)

    def test_no_mean_call_for_single_shortlisted_move(self):
        state = gd.deal(gd.FIRST)
        actor = self.ensemble(state)
        actor.first.rank.return_value = (0, encode(state.actions()[0]), [0.0])
        linear = Mock()
        step = gd.step(state, (actor, actor), "mean-7", linear=linear)
        self.assertEqual((step.rows, step.native_ns), (0, []))
        linear.predict.assert_not_called()
        actor.second.rank.assert_not_called()


if __name__ == "__main__":
    unittest.main()
