"""Exercise replay guards with standard-library fixtures, never real checkpoints."""

import sys
import unittest
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend import dz_choice as dz
from benchmarks.backend.test_ranking import Control


class DouZeroTests(unittest.TestCase):
    def test_stage_uses_verified_bytes_only(self):
        groups, pins = dz.audit.declarations()
        raw = b"opaque fixture"
        digest = sha256(raw).hexdigest()
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache, out = root / dz.audit.DD, root / "private"
            cache.mkdir(parents=True)
            out.mkdir()
            for prefix in ("WP", "ADP", "Res"):
                for role in dz.audit.ROLES:
                    path = dz.audit.DD + f"{prefix}-{role}.ckpt"
                    (root / path).write_bytes(raw)
                    pins[path] = {"fixture": digest}
            (cache / "plugin.py").write_bytes(b"raise AssertionError")
            (cache / "WP-landlord.ckpt").write_bytes(b"wrong")
            (cache / "WP-landlord_up.ckpt").unlink()
            (cache / "WP-landlord_up.ckpt").symlink_to(cache / "WP-landlord_down.ckpt")
            (cache / "ADP-landlord.ckpt").unlink()
            pins[dz.audit.DD + "Res-landlord.ckpt"] = {}
            pins[dz.audit.DD + "Res-landlord_down.ckpt"]["conflict"] = "0" * 64
            with patch.object(dz.audit, "declarations", return_value=(groups, pins)):
                _, hashes, issues = dz.stage(root, out)
            self.assertEqual(len(hashes), 4)
            self.assertEqual(set(hashes.values()), {digest})
            self.assertEqual(
                {Path(p).name: issue for p, issue in issues.items()},
                {
                    "WP-landlord.ckpt": "unverified",
                    "WP-landlord_up.ckpt": "unsafe_or_unreadable",
                    "ADP-landlord.ckpt": "missing",
                    "Res-landlord.ckpt": "unverified",
                    "Res-landlord_down.ckpt": "unverified",
                },
            )
            self.assertEqual({p.name for p in out.iterdir()}, {Path(p).name for p in hashes})
            self.assertTrue(all(p.read_bytes() == raw for p in out.iterdir()))

    def test_assets_cannot_supply_modules_or_library(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(sys, "path", [str(root)]), self.assertRaises(ValueError):
                dz.run(root, None)
            with self.assertRaises(ValueError):
                dz.run(root, root)

    @staticmethod
    def replay(candidate=False):
        chooser = dz.Chooser(dz.Uniform(Control())) if candidate else None
        return dz.Replay(10**24, chooser)

    def test_first_tie_maps_back_to_certificate_order(self):
        record = self.replay(True)
        record.turn(dz.api.new_game(dz.FIRST))
        scores = [1.0, -0.0, -2.0, 0.0]
        self.assertEqual(record.maximum([3, 2, 1], key=scores.__getitem__), 3)
        self.assertEqual((record.chooser.calls, record.chooser.ties, record.keys), (1, 1, 3))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            record.maximum([1, 3], key=scores.__getitem__)

    def test_invalid_selection_or_late_call(self):
        state = dz.api.new_game(dz.FIRST)
        with self.assertRaisesRegex(ValueError, "limit"):
            dz.Replay(0).turn(state)
        for labels, scores in (
            ([], []),
            ([1], [0]),
            ([1, 1], [0, 0]),
            ([1, 2], [1, float("nan")]),
            ([1, 2], [float("inf"), 0]),
            ([0, 1], [1]),
        ):
            record = self.replay(True)
            record.turn(state)
            with self.assertRaises(ValueError):
                record.pick(labels, scores, None)
            self.assertEqual(record.chooser.calls, 0)

    def test_fixed_game_rejects_score_successor_settlement_or_count_drift(self):
        def play(candidate, losing_score):
            record = self.replay(candidate)

            def choose(view):
                if not record.calls:
                    record.networks.append(("WP", "landlord", "<f4", b"fixture"))
                    return record.maximum([0, 1], key=[1.0, losing_score].__getitem__)
                return 0

            record.fixed(dz.FIRST, choose)
            return record

        original = play(False, -0.0)
        candidate = play(True, -0.0)
        game = dz.verify(dz.FIRST, original, candidate)
        self.assertEqual(game["bids"], [0, 1, 0])
        self.assertEqual(game["landlord"], dz.FIRST % 3)
        self.assertEqual(game["steps"], len(candidate.times))
        self.assertEqual((game["calls"], game["verified_scores"]), (1, 2))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            dz.verify(dz.FIRST, original, play(True, +0.0))
        with (
            patch.object(candidate, "settlement", {"scores": [0, 0, 0]}),
            self.assertRaises(ValueError),
        ):
            dz.verify(dz.FIRST, original, candidate)
        with patch.object(candidate, "native_ns", []), self.assertRaises(ValueError):
            dz.verify(dz.FIRST, original, candidate)
        first = candidate.steps[0]
        candidate.steps[0] = (first[0], replace(first[1], bid=3), *first[2:])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            dz.verify(dz.FIRST, original, candidate)

    def test_play_game_runs_its_own_auction_and_continuation(self):
        # Avoid NumPy even at import time. A pass-only fixture ends in a genuine
        # three-pass draw, impossible under the five other cases' fixed contract.
        import benchmarks.doudizhu as package

        fake = SimpleNamespace(choose=lambda view: 0)
        with patch.dict(sys.modules), patch.dict(vars(package), rerank=fake):
            from benchmarks.doudizhu import play

            with patch.object(play, "rerank", fake):
                game = partial(play.game, seat=0, auto=True)
                original, candidate = self.replay(), self.replay(True)
                for record in (original, candidate):
                    record.equilibrium(dz.FIRST, partial(game, equilibrium=True))
                checked = dz.verify(dz.FIRST, original, candidate)
                self.assertEqual(checked["bids"], [0, 0, 0])
                self.assertEqual(checked["plan_checks"], 3)
                self.assertEqual(checked["plan_actions"], 0)
                self.assertIsNone(checked["landlord"])
                with self.assertRaisesRegex(ValueError, "bypassed"):
                    self.replay().equilibrium(dz.FIRST, partial(game, equilibrium=False))
