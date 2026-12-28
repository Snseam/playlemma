"""Byte-for-byte GD108 move enumeration against the Python referee."""

import ctypes as ct
import random
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.guandan.frontier.external import KINDS
from projects.guandan.cards import DECK, SMALL, legal, parse, wild

WIDTH = 14
LIMIT = 4096
LEAD = (-1, 0, 0)
MIXED = parse("♠A ♠A ♥A ♠2 ♠2 ♥2 ♠3 ♠3 ♠4 ♠5 ♠10 ♠J ♠Q ♠K ♥7 ♥7 小王 小王 大王 大王")
TEN = parse("♥7 ♥7 ♠8 ♠8 ♥8 ♥8 ♣8 ♣8 ♦8 ♦8")


class GDMovesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if compiler is None:
            raise unittest.SkipTest("GD108 native tests need clang++ or g++")
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        mac = sys.platform == "darwin"
        library = Path(tmp.name) / ("moves.dylib" if mac else "moves.so")
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-dynamiclib" if mac else "-shared",
                str(Path(__file__).with_name("gd_moves.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        cls.moves = ct.CDLL(str(library)).gd_moves_v1
        ptr = ct.POINTER(ct.c_uint8)
        cls.moves.argtypes = [
            ptr,
            ct.c_size_t,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ptr,
            ct.c_size_t,
        ]
        cls.moves.restype = ct.c_int

    def call(self, hand, level, query, capacity, expected, *, null_hand=False, null_out=False):
        cards = (ct.c_uint8 * len(hand))(*hand)
        # Back even tiny capacities with a full buffer so overruns hit sentinels.
        before = b"\xa5" * ((LIMIT + 2) * WIDTH)
        buf = bytearray(before)
        out = (ct.c_uint8 * (LIMIT * WIDTH)).from_buffer(buf, WIDTH)
        result = self.moves(
            None if null_hand else cards,
            len(hand),
            level,
            *query,
            None if null_out else out,
            capacity,
        )
        self.assertEqual(result, expected)
        self.assertEqual(bytes(cards), bytes(hand))
        self.assertEqual(buf[:WIDTH], before[:WIDTH])
        # On -2 the caller must discard all rows, including any written prefix.
        end = WIDTH if result == -1 else WIDTH * (1 + capacity)
        self.assertEqual(buf[end:], before[end:])
        if result >= 0:
            return buf[WIDTH : WIDTH * (1 + result)]

    def check_legal(self, hand, level, target=None, capacity=LIMIT):
        moves = legal(hand, level, target)
        query = LEAD if target is None else (KINDS.index(target.kind), *target.strength(level))
        if len(moves) > capacity:
            self.call(hand, level, query, capacity, -2)
            return
        data = self.call(hand, level, query, capacity, len(moves))
        for i, move in enumerate(moves):
            header = (KINDS.index(move.kind), move.rank, move.pair, len(move.cards))
            row = bytes((*header, *move.cards)).ljust(WIDTH, b"\0")
            self.assertEqual(data[i * WIDTH : (i + 1) * WIDTH], row, f"row {i}: {move}")

    def test_declarations_and_following(self):
        # Natural flushes, voluntary wild substitutions, both ends of ace runs,
        # joker pairs, four kings, and identical cards with distinct declarations.
        hands = (
            MIXED,
            TEN,
            parse("♥7 ♥7"),
            parse("♠A ♠2 ♠3 ♠4 ♠5"),
            parse("♠3 ♠4 ♠5 ♠6 ♥7"),
            parse("♠7 ♠7 ♥7 ♥7 ♣7 ♣7 ♦7 ♦7"),
        )
        targets = {}
        for hand in hands:
            with self.subTest(hand=hand):
                self.check_legal(hand, 7)
            for move in legal(hand, 7):
                targets.setdefault((move.kind, move.strength(7)), move)
        self.assertEqual({m.kind for m in targets.values()}, set(KINDS[1:]))
        for target in targets.values():
            for hand in (MIXED, TEN):
                with self.subTest(hand=hand, target=target):
                    self.check_legal(hand, 7, target)

    def test_seeded_hands(self):
        rng = random.Random(108)
        for n in range(28):
            level = 2 + n % 13
            heart = wild(level)
            deck = [c for c in DECK if c != heart]
            for count in range(min(n, 2) + 1):
                draw = rng.sample(deck, n - count + 12)
                hand = tuple(sorted(draw[:-12] + [heart] * count))
                target = rng.choice(legal(tuple(sorted(draw[-12:])), level))
                with self.subTest(hand=hand, level=level, target=target):
                    self.check_legal(hand, level)
                    self.check_legal(hand, level, target)

    def test_capacity_and_overflow(self):
        # One more unpaired joker adds exactly one single beyond the ABI limit.
        hand = (
            8,
            9,
            10,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            24,
            25,
            26,
            28,
            32,
            33,
            36,
            37,
            57,
        )
        self.assertEqual(len(legal(hand, 14)), LIMIT)
        overflow = hand + (SMALL,)
        self.assertEqual(len(legal(overflow, 14)), LIMIT + 1)
        self.check_legal(hand, 14)
        self.check_legal(hand, 14, capacity=LIMIT - 1)
        self.check_legal(overflow, 14)
        self.check_legal((8,), 14, capacity=0)
        self.check_legal((8,), 14, capacity=1)
        # A large lead set must not overflow a small, filtered follow set.
        kings = next(m for m in legal(MIXED, 7) if m.kind == "kings")
        self.check_legal(overflow, 14, kings, capacity=1)
        self.check_legal(overflow, 14, kings, capacity=0)
        single = legal((8,), 14)[0]
        count = len(legal(overflow, 14, single))
        self.check_legal(overflow, 14, single, capacity=count)
        self.check_legal(overflow, 14, single, capacity=count - 1)

    def test_null_empty_spans(self):
        self.call((), 7, LEAD, 0, 0, null_hand=True, null_out=True)
        self.call((8,), 7, LEAD, 0, -2, null_out=True)

    def test_invalid_arguments(self):
        self.call((8,), 7, LEAD, LIMIT, -1, null_hand=True)
        self.call((8,), 7, LEAD, LIMIT, -1, null_out=True)
        self.call((8,), 7, LEAD, LIMIT + 1, -1)
        for hand in (
            (0,),
            (7,),
            (61,),
            (62,),
            (63,),
            (65,),
            (255,),
            (9, 8),
            (8, 8, 8),
            tuple(range(8, 36)),
        ):
            with self.subTest(hand=hand):
                self.call(hand, 7, LEAD, LIMIT, -1)
        for level in (1, 15):
            with self.subTest(level=level):
                self.call((8,), level, LEAD, LIMIT, -1)
        for query in (
            (-2, 0, 0),
            (0, 0, 0),
            (11, 0, 0),
            (-1, 1, 0),
            (-1, 0, 1),
            (1, -1, 2),
            (1, 0, -1),
            (1, 0, 18),
            (1, 0, 7),
            (3, 0, 16),
            (5, 0, 2),
            (7, 0, 4),
            (8, 6, 2),
            (8, 13, 2),
            (8, 10, 15),
            (9, 5, 8),
            (10, 12, 1),
        ):
            with self.subTest(query=query):
                self.call((8,), 7, query, LIMIT, -1)


if __name__ == "__main__":
    unittest.main()
