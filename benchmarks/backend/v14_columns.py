"""Opt-in V14 continuation adapter for isolated offline workers only."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import v14_replay
from benchmarks.backend.doudizhu import require

ENGINE = "8f08c19bf884f233c01df09fae5d8595a580b8cc27fd62f9d55106ed7dc51e9d"
ROLLER = "v12/cache/accel-*.so"
FAULTS = ("submit", "left", "right", "matrix")


def separate(actor, stack):
    """Never share the native model's mutable cache between the two calls."""
    source = actor.roller.lib
    path = Path(stack.enter_context(TemporaryDirectory())) / "continuation.so"
    original = Path(source._name)
    digest = v14_replay.sha(original)
    path.write_bytes(original.read_bytes())
    require(v14_replay.sha(path) == digest, "continuation copy")
    replica = ct.CDLL(str(path))
    for symbol in ("fast11_init", "fast11_evaluate"):
        a, b = getattr(source, symbol), getattr(replica, symbol)
        require(ct.cast(a, ct.c_void_p).value != ct.cast(b, ct.c_void_p).value, "shared cache")
        b.argtypes, b.restype = a.argtypes, a.restype
    weights = actor.buf
    require(sha256(weights).hexdigest() == v14_replay.baseline()[0][v14_replay.ROLLER], "roller")
    require(
        replica.fast11_init(weights.ctypes.data_as(ct.POINTER(ct.c_float)), len(weights)) == 1,
        "private init",
    )
    return replica, digest


def valid(data):
    ints = memoryview(data).cast("i")
    n = len(ints) // 2
    return all(-110 <= x <= 110 for x in ints[:n]) and all(x in (-1, 1) for x in ints[n:])


class Continuations:
    def __init__(self, session, original, helper, mode):
        self.session = session
        self.original = original
        self.helper = helper
        self.mode = mode
        self.cells = 0
        self.recomputed = 0
        self.untouched = 0

    def __call__(self, *args):
        enemy = args[2]
        na, worlds, nw, points, signs = args[6:]
        if not (4 <= enemy <= 15 and 2 <= na <= 6 and nw in (192, 352, 384)):
            self.untouched += 1
            return self.original(*args)

        def part(fn, side, start, count):
            slot = ct.c_int * (na * count)
            p, s = slot(), slot()
            h = ct.cast(ct.cast(worlds, ct.c_void_p).value + 8 * start, ct.POINTER(ct.c_uint64))
            require(fn(*args[:7], h, count, p, s) == 1, "partial evaluation")
            if self.mode == side:
                raise ArithmeticError(side)
            if self.mode == "matrix" and side == "right":
                s[-1] = 0
            return bytes(p) + bytes(s)

        data = self.session.run(
            2 * na,
            nw,
            4,
            lambda start, n: part(self.original, "left", start, n),
            lambda start, n: part(self.helper, "right", start, n),
            valid,
        )
        if data is None:
            self.recomputed += int(self.session.bypassed == 0)
            return self.original(*args)
        size = 4 * na * nw
        require(len(data) == 2 * size, "publication size")
        ct.memmove(points, data[:size], size)
        ct.memmove(signs, data[size:], size)
        self.cells += na * nw
        return 1


def attach(stack, actor, mode):
    from chalkstub import columns

    require(v14_replay.sha(Path(columns.__file__)) == ENGINE, "column engine version")
    require(ct.sizeof(ct.c_int) == 4, "int32")
    replica, pin = separate(actor, stack)
    session = stack.enter_context(columns.OrderedColumns())
    lib = actor.roller.lib
    adapter = Continuations(session, lib.fast11_evaluate, replica.fast11_evaluate, mode)
    if mode == "submit":
        stack.enter_context(
            patch.object(ThreadPoolExecutor, "submit", side_effect=RuntimeError("submit"))
        )
    stack.enter_context(patch.object(lib, "fast11_evaluate", adapter))
    return adapter, pin
