"""Single-owner, offline GD108 adapters. No service import or persistent patch."""

import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
from operator import index
from pathlib import Path
from unittest.mock import patch

from benchmarks.guandan.frontier.external import KINDS
from projects.guandan import game
from projects.guandan.cards import Move, legal

LIMIT = 4096
STRIDE = 14


class PackedMoves:
    """Immutable bytes owned by this observation. Only decode requested moves."""

    __slots__ = ("data", "key")

    def __init__(self, data, key):
        self.data = data
        self.key = key

    def __len__(self):
        return len(self.data) // STRIDE

    def __getitem__(self, i):
        i = index(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        start = i * STRIDE
        kind, rank, pair, n = self.data[start : start + 4]
        cards = tuple(self.data[start + 4 : start + 4 + n])
        return Move(KINDS[kind], cards, rank, pair)


class Adapter:
    """Accept a trusted local build explicitly. Count all original-path fallbacks."""

    def __init__(self, library, *, capacity=LIMIT):
        if type(capacity) is not int or not 1 <= capacity <= LIMIT:
            raise ValueError("invalid move capacity")
        self.capacity = capacity
        self.buffer = ct.create_string_buffer(capacity * STRIDE)
        self.move_calls = self.row_calls = self.fallbacks = 0
        self.legal = lru_cache(maxsize=1)(self.generate)
        self.moves = self.rows = None
        if library is None:
            return
        try:
            lib = ct.CDLL(str(Path(library).resolve(strict=True)))
            moves, rows = lib.gd_moves_v1, lib.gd_rows_v1
        except (OSError, AttributeError):
            return
        moves.argtypes = (
            ct.c_char_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_size_t,
        )
        rows.argtypes = (
            ct.c_char_p,
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
        )
        moves.restype = rows.restype = ct.c_int
        self.moves, self.rows = moves, rows

    def generate(self, hand, level, target=None):
        if self.moves is not None and hand:
            wanted, tier, power = (
                (-1, 0, 0)
                if target is None
                else (KINDS.index(target.kind), *target.strength(level))
            )
            raw = bytes(hand)
            n = self.moves(raw, len(raw), level, wanted, tier, power, self.buffer, self.capacity)
            if 0 < n <= self.capacity:
                self.move_calls += 1
                return PackedMoves(self.buffer[: n * STRIDE], (hand, level, target))
        self.fallbacks += 1
        return legal(hand, level, target)

    def encode(self, obs, np, original):
        choices = obs.moves
        if isinstance(choices, PackedMoves):
            if choices.key != (obs.hand, obs.level, obs.target):
                raise ValueError("move table belongs to another observation")
            view = bytearray((obs.seat, obs.level, *obs.counts, *obs.hand))
            for seat, move in obs.history:
                view.append(seat)
                view.append(len(move.cards))
                view.extend(move.cards)
            row_count = len(choices)
            result = np.empty((row_count, 567), dtype=np.float32)
            if (
                self.rows is not None
                and self.rows(
                    bytes(view), len(view), choices.data, row_count, result.ctypes.data, result.size
                )
                == 0
            ):
                self.row_calls += 1
                return result
            self.fallbacks += 1
        return original(obs)

    @contextmanager
    def install(self, model, *, write_rows):
        """One isolated process, one evaluation. Restore even on a failed replay."""
        original = model.features
        with patch.object(game, "legal", self.legal):
            if write_rows:
                with patch.object(
                    model, "features", lambda obs: self.encode(obs, model.np, original)
                ):
                    yield
            else:
                yield
