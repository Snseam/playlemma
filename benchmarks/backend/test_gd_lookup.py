"""Contract tests for the V8/V9 legal-table adapter and two frozen runs."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.backend import gd_lookup_trial as trial
from benchmarks.backend.coverage import RESULTS
from benchmarks.backend.gd_lookup import IndexedMoves, LookupAdapter
from benchmarks.backend.gd_rows import PackedMoves
from projects.guandan import cards, game
from research.guandan.v9.policy import encode

LIBRARY = os.environ.get("GD_LOOKUP_LIBRARY")
HAND = (8, 8, 9, 12, 12, 13, 16, 16, 20, 24, 25)


class Mapping(unittest.TestCase):
    def test_wire_order_is_not_model_order(self):
        # These IDs are 5, 6, 7 in the referee table but 6, 7, 5 in the policy.
        moves = cards.legal(HAND, 7)
        for kind, wire in (("pairs", 5), ("triples", 6), ("straight", 7)):
            move = next(m for m in moves if m.kind == kind)
            original = encode(move)
            self.assertNotEqual(original[0], wire)
            expected = bytes([wire]) + original[1:]

            def lookup(data, size, key, length, expected=expected):
                self.assertEqual((size, length, key, data), (14, 14, expected, expected))
                return 0

            adapter = SimpleNamespace(lookup=lookup, lookups=0)
            table = IndexedMoves(PackedMoves(expected, None), adapter)
            self.assertEqual(table.index(move), 0)
            self.assertEqual(adapter.lookups, 1)

    def test_bad_lookup_cannot_choose_a_different_move(self):
        packed = PackedMoves(bytes(14) + encode(cards.Move("single", (8,), 2)), None)
        for value in (-2, -1, 0, 2):
            owner = SimpleNamespace(lookup=lambda *_, value=value: value, lookups=0)
            with self.assertRaises(ValueError):
                IndexedMoves(packed, owner).index(packed[1])
            self.assertEqual(owner.lookups, 0)

    def test_missing_library_and_restore_on_exception(self):
        adapter = LookupAdapter(None)
        state = game.deal(92029001, 2)
        expected = state.observe()
        with self.assertRaisesRegex(RuntimeError, "stop"), adapter.active():
            obs = state.observe()
            self.assertIsInstance(obs.moves, tuple)
            self.assertEqual(obs, expected)
            raise RuntimeError("stop")
        self.assertIs(game.legal, cards.legal)
        self.assertEqual((adapter.fallbacks, adapter.move_calls, adapter.lookups), (1, 0, 0))

    def test_incomplete_library_uses_the_original_referee(self):
        library = SimpleNamespace(gd_moves_v1=SimpleNamespace(), gd_rows_v1=SimpleNamespace())
        with patch("ctypes.CDLL", return_value=library):
            adapter = LookupAdapter(__file__)
        self.assertEqual(adapter.legal(HAND, 7), cards.legal(HAND, 7))
        self.assertEqual(adapter.fallbacks, 1)


@unittest.skipUnless(LIBRARY, "set GD_LOOKUP_LIBRARY to a trusted local build")
class NativeMapping(unittest.TestCase):
    def test_alignment_width_capacity_and_first_occurrence(self):
        lookup = LookupAdapter(LIBRARY).lookup
        data = bytes(range(28))
        self.assertEqual(lookup(data, 28, data[1:15], 14), -1)
        self.assertEqual(lookup(data, 27, data[:14], 14), -2)
        self.assertEqual(lookup(data, 28, data[:13], 13), -2)
        self.assertEqual(lookup(data * 2, 56, data[14:], 14), 1)
        self.assertEqual(lookup(bytes(14 * 4097), 14 * 4097, bytes(14), 14), -2)
        self.assertEqual(lookup(None, 14, bytes(14), 14), -2)

    def test_all_declarations_and_capacity_fallback(self):
        expected = cards.legal(HAND, 7)
        adapter = LookupAdapter(LIBRARY)
        table = adapter.legal(HAND, 7)
        self.assertIsInstance(table, IndexedMoves)
        self.assertEqual(tuple(table), expected)
        # Force reuse of the native scratch space. The first table still owns its bytes.
        adapter.legal((8,), 7)
        for move in expected:
            self.assertEqual(table.index(move), expected.index(move))
        with self.assertRaises(ValueError):
            table.index(cards.PASS)
        self.assertEqual(adapter.lookups, len(expected))
        for restore in (True, False):
            small = LookupAdapter(LIBRARY, restore=restore, capacity=1)
            self.assertEqual(small.legal(HAND, 7), expected)
            self.assertEqual((small.move_calls, small.lookups, small.fallbacks), (0, 0, 1))


class Records(unittest.TestCase):
    @staticmethod
    def reports():
        return [
            json.loads((RESULTS / f"gd-lookup-{name}.json").read_bytes())
            for name in ("trial", "repeat")
        ]

    def test_both_attempts_are_required(self):
        reports = self.reports()
        self.assertEqual(set(trial.joint(reports)), set(trial.CASES))
        for pair in (reports[:1], reports[::-1], [reports[0]] * 2):
            with self.assertRaises(ValueError):
                trial.joint(pair)

    def test_bad_trial_cannot_promote_a_model(self):
        for change in (
            lambda r: r["trials"].pop(),
            lambda r: r["trials"][2].update(lookups=0),
            lambda r: r["trials"][0].update(fallbacks=True),
            lambda r: r["trials"][1].update(first=92030001),
            lambda r: r["trials"][0]["timing"]["samples_ns"].pop(),
            lambda r: r["trials"][0].update(setup_ns=1.0),
            lambda r: r["trials"][0]["traces"].reverse(),
            lambda r: r["trials"][0].update(peak_rss_bytes=trial.LIMIT + 1),
            lambda r: r["audit"]["cases"][trial.CASES[1]][1].update(returned=1),
            lambda r: r["decisions"].clear(),
        ):
            reports = self.reports()
            change(reports[0])
            with self.assertRaises(ValueError):
                trial.joint(reports)
