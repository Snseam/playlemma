"""Offline GD108 legal table for unmodified Actor and Student calls."""

import ctypes as ct
from pathlib import Path
from unittest.mock import patch

from benchmarks.backend.gd_rows import KINDS, LIMIT, STRIDE, Adapter, PackedMoves
from projects.guandan import game


class IndexedMoves(PackedMoves):
    __slots__ = ("owner",)

    def __init__(self, table, owner):
        super().__init__(table.data, table.key)
        self.owner = owner

    def index(self, move):
        # Actor and Student decode to Move before this call. Their native
        # enum order for straight/pairs/triples differs from the table.
        if len(move.cards) > 10:
            raise ValueError("oversized declaration")
        key = bytes(
            (KINDS.index(move.kind), move.rank, move.pair, len(move.cards), *move.cards)
        )
        key = key.ljust(STRIDE, b"\0")
        i = self.owner.lookup(self.data, len(self.data), key, len(key))
        if not 0 <= i < len(self) or self[i] != move:
            raise ValueError("declaration not in the referee table")
        self.owner.lookups += 1
        return i


class LookupAdapter(Adapter):
    """Use a complete tuple as the control, or decode only the selected row."""

    def __init__(self, library, *, restore=False, capacity=LIMIT):
        super().__init__(library, capacity=capacity)
        self.restore = restore
        self.lookups = 0
        self.lookup = None
        if self.moves is None:
            return
        try:
            lookup = ct.CDLL(str(Path(library).resolve(strict=True))).gd_lookup_v1
        except (OSError, AttributeError):
            self.moves = None
            return
        lookup.argtypes = (ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t)
        lookup.restype = ct.c_int
        self.lookup = lookup

    def generate(self, hand, level, target=None):
        table = super().generate(hand, level, target)
        if not isinstance(table, PackedMoves):
            return table
        return tuple(table) if self.restore else IndexedMoves(table, self)

    def active(self):
        return patch.object(game, "legal", self.legal)
