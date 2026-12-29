"""Public duel and archived cold-process controls. No private data required."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from benchmarks.backend import gd_safe as trial
from benchmarks.backend.coverage import RESULTS
from benchmarks.backend.gd_rows import Adapter, PackedMoves
from benchmarks.guandan.frontier.external import KINDS
from projects.guandan import cards, game
from research.guandan import guard


def reports():
    return [
        json.loads((RESULTS / f"gd-safe-{name}.json").read_bytes())
        for name in ("trial", "repeat")
    ]


def pack(move):
    header = bytes([KINDS.index(move.kind), move.rank, move.pair, len(move.cards)])
    return (header + bytes(move.cards)).ljust(14, b"\0")


class Duel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reach a real duel using only the public game API. Keep the first longest move.
        state = game.deal(0, 7)
        for _ in range(79):
            moves = state.actions()
            state = state.play(max(range(len(moves)), key=lambda i: len(moves[i].cards)))
        cls.state = state
        cls.obs = state.observe()
        packed = PackedMoves(
            b"".join(map(pack, cls.obs.moves)), (cls.obs.hand, cls.obs.level, cls.obs.target)
        )
        cls.alt = replace(cls.obs, moves=packed)

    def test_real_correction_preserves_referee(self):
        self.assertTrue(guard.applicable(self.obs))
        self.assertEqual(tuple(self.alt.moves), self.obs.moves)
        self.assertEqual(guard.correct(self.obs, 0), 7)
        with self.assertRaisesRegex(ValueError, "动作表"):
            guard.correct(self.alt, 0)
        actor = trial.SafeRows(lambda obs: 0)
        with patch.object(game, "legal", side_effect=AssertionError) as outer:
            self.assertEqual(actor(self.alt), 7)
            self.assertIs(game.legal, outer)
        self.assertIs(game.legal, cards.legal)
        self.assertEqual(actor.restored, 1)

    def test_missing_library_falls_back_through_original_solver(self):
        adapter = Adapter(None)
        actor = trial.SafeRows(lambda obs: 0)
        with patch.object(game, "legal", adapter.legal):
            self.assertEqual(actor(self.state.observe()), 7)
            self.assertIs(game.legal, adapter.legal)
        self.assertEqual((actor.restored, adapter.fallbacks, adapter.move_calls), (0, 1, 0))

    def test_solver_error_restores_outer_adapter(self):
        actor = trial.SafeRows(lambda obs: 0)
        with (
            patch.object(game, "legal", side_effect=AssertionError) as outer,
            patch.object(guard, "solve", side_effect=RuntimeError("stop")),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                actor(self.alt)
            self.assertIs(game.legal, outer)
        self.assertIs(game.legal, cards.legal)

    def test_outside_duel_does_not_materialize_moves(self):
        obs = replace(self.alt, order=())
        actor = trial.SafeRows(lambda obs: 0)
        with patch.object(PackedMoves, "__getitem__", side_effect=AssertionError):
            self.assertEqual(actor(obs), 0)
        self.assertEqual(actor.restored, 0)


class SafeTrials(unittest.TestCase):
    def test_four_gates_and_order(self):
        a, b = reports()
        self.assertEqual(trial.joint([a, b]), "local_trial")
        for data in ([a], [a, a], [b, a], [a, b, a]):
            with self.assertRaises(ValueError):
                trial.joint(data)
        self.assertTrue(trial.passes((100, 100), (90, 110)))
        self.assertFalse(trial.passes((100, 100), (91, 110)))
        self.assertFalse(trial.passes((100, 100), (90, 111)))

    def test_corrections_cannot_be_dropped_or_relabelled(self):
        for mutation in ("skip", "change", "bool", "audit"):
            data = reports()
            report = data[0]
            events = report["blocks"][0][1]["guard"]
            corrected = next(e for g in events for e in g if e[1] != e[2])
            self.assertEqual(corrected[1], 0)
            if mutation == "skip":
                events.clear()
            elif mutation == "change":
                corrected[2] = corrected[1]
            elif mutation == "bool":
                corrected[1] = False
            else:
                for r in data:
                    for g in r["audit"]["games"]:
                        g["guard"] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                trial.joint(data)

    def test_original_and_candidate_counts_are_exact(self):
        for key, value in (
            ("restored", 8),
            ("fallbacks", 1),
            ("row_calls", 0),
            ("move_calls", 0),
            ("traces", []),
            ("setup_ns", True),
        ):
            data = reports()
            data[1]["blocks"][0][1][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                trial.joint(data)

    def test_second_run_setup_cost_can_reverse_verdict(self):
        data = reports()
        report = data[1]
        candidate = report["blocks"][0][1]
        delay = 1_000_000_000
        candidate["setup_ns"] += delay
        candidate["elapsed_ns"] += delay
        report["wall_ns"] += delay
        with self.assertRaises(ValueError):
            trial.joint(data)
        report["decision"] = "retain_original"
        self.assertEqual(trial.joint(data), "retain_original")
