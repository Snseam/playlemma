"""Offline GD108 adapter checks. Set GD_ROWS_LIBRARY only for a trusted local build."""

import ctypes as ct
import os
import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from benchmarks.backend.gd_rows import STRIDE, Adapter, PackedMoves
from benchmarks.guandan.frontier import external
from projects.guandan import game
from projects.guandan.cards import PASS, legal, parse

STATE = game.State(((8, 12), (16,), (20,), (24,)), 0, level=7)
LIBRARY = os.environ.get("GD_ROWS_LIBRARY")


class AdapterTests(unittest.TestCase):
    def test_missing_library(self):
        obs = STATE.observe()
        for path in (None, os.path.join(__file__, "missing.dylib")):
            with self.subTest(path=path):
                adapter = Adapter(path)
                model = SimpleNamespace(np=None, features=Mock(return_value="python"))
                with adapter.install(model, write_rows=True):
                    self.assertEqual(STATE.observe(), obs)
                    self.assertEqual(model.features(STATE.observe()), "python")
                model.features.assert_called_once_with(obs)
                self.assertEqual(
                    (adapter.move_calls, adapter.row_calls, adapter.fallbacks), (0, 0, 1)
                )

    def test_overflow_discards_entire_prefix(self):
        expected = STATE.observe()
        for result in (-2, 2):
            with self.subTest(result=result):
                adapter = Adapter(None, capacity=1)
                adapter.buffer.raw = bytes([255]) * STRIDE
                adapter.moves = Mock(return_value=result)
                adapter.rows = Mock()
                model = SimpleNamespace(np=None, features=Mock())
                with adapter.install(model, write_rows=True):
                    actual = STATE.observe()
                    self.assertEqual(actual, expected)
                    model.features(actual)
                model.features.assert_called_once_with(expected)
                adapter.rows.assert_not_called()
                self.assertEqual((adapter.move_calls, adapter.fallbacks), (0, 1))

    def test_cache_and_observation_key(self):
        adapter = Adapter(None, capacity=1)
        adapter.moves = Mock(return_value=1)
        state = replace(STATE, turn=1)
        adapter.buffer.raw = bytes((1, 4, 0, 1, 16)).ljust(STRIDE, b"\0")
        model = SimpleNamespace(np=None, features=Mock())
        with adapter.install(model, write_rows=True):
            obs = state.observe()
            self.assertIsInstance(obs.moves, PackedMoves)
            self.assertIs(state.actions(), obs.moves)
            adapter.moves.assert_called_once()
            adapter.buffer.raw = bytes(STRIDE)
            self.assertEqual(tuple(obs.moves), legal(obs.hand, obs.level))
            for change in ({"level": 8}, {"hand": (20,)}, {"target": obs.moves[0]}):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "observation"):
                    model.features(replace(obs, **change))
        model.features.assert_not_called()

    def test_restore_on_normal_and_exceptional_exit(self):
        original = game.legal
        for write_rows in (False, True):
            adapter = Adapter(None)
            features = Mock()
            model = SimpleNamespace(features=features)
            for fail in (False, True):
                with self.subTest(write_rows=write_rows, fail=fail):
                    expected = (
                        self.assertRaisesRegex(RuntimeError, "replay failed")
                        if fail
                        else nullcontext()
                    )
                    with expected, adapter.install(model, write_rows=write_rows):
                        self.assertIs(game.legal, adapter.legal)
                        self.assertEqual(model.features is features, not write_rows)
                        if fail:
                            raise RuntimeError("replay failed")
                    self.assertIs(game.legal, original)
                    self.assertIs(model.features, features)


@unittest.skipUnless(LIBRARY, "set GD_ROWS_LIBRARY to a trusted local build")
class NativeRowsTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Adapter(LIBRARY)
        self.assertIsNotNone(self.adapter.rows, "GD_ROWS_LIBRARY failed to load")

    def test_invalid_packets_leave_output_untouched(self):
        view = bytes((0, 7, 2, 1, 1, 1, 8, 12))
        moves = self.adapter.legal((8, 12), 7)
        self.assertEqual(len(moves), 2)
        data = moves.data
        size = 567 * len(moves)
        output = (ct.c_float * (size + 1))(*([-7.0] * (size + 1)))
        before = bytes(output)
        # Corrupt the second action so a partial first-row write is observable.
        for packet, actions, capacity, code in (
            (view, data, size - 1, -1),
            (view, data, size + 1, -1),
            (view[:-1], data, size, -2),
            (view + bytes((1, 2, 16)), data, size, -2),
            (view, data[:-1] + bytes((1,)), size, -3),
            (view, data[: STRIDE + 4] + bytes((61,)) + data[STRIDE + 5 :], size, -3),
        ):
            with self.subTest(packet=packet, actions=actions, capacity=capacity):
                self.assertEqual(
                    self.adapter.rows(packet, len(packet), actions, len(moves), output, capacity),
                    code,
                )
                self.assertEqual(bytes(output), before)

    def test_danzero_features(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy unavailable")
        model = object.__new__(external.DanZero)
        model.np = np
        model.eye = np.eye(28, dtype=np.float32)

        def compare(state):
            obs = state.observe()
            expected = model.features(obs)
            calls = self.adapter.row_calls
            with self.adapter.install(model, write_rows=True):
                packed = state.observe()
                self.assertEqual(tuple(packed.moves), obs.moves)
                actual = model.features(packed)
            self.assertEqual(self.adapter.row_calls, calls + 1)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_array_equal(actual, expected)
            return actual

        hand = parse("♥7 ♥7 ♠3 ♠3 ♠4 ♠5 ♠6 小王 小王 大王")
        state = game.State((hand, (32,), (36,), (40,)), 0, level=7)
        np.testing.assert_array_equal(
            compare(state), compare(replace(state, hands=(hand, (40,), (36,), (32,))))
        )

        # Seat 0 goes out. All live seats pass, then its partner takes the lead.
        state = game.State(((8,), (12,), (16, 20), (24,)), 0, level=7).play(0)
        self.assertEqual(state.order, (0,))
        for seat in (1, 2, 3):
            self.assertEqual(state.turn, seat)
            compare(state)
            state = state.play(state.actions().index(PASS))
        self.assertEqual((state.turn, state.target), (2, None))
        compare(state)
        state = state.play(0)
        compare(state.play(state.actions().index(PASS)))
        self.assertEqual(self.adapter.fallbacks, 0)


if __name__ == "__main__":
    unittest.main()
