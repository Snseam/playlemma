"""Offline V7 adapter. Bind just one Agent in one single-threaded replay process."""

import ctypes as ct
import math
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from benchmarks.backend.doudizhu import require
from benchmarks.backend.root_score import LIMIT

FLOATS = ct.POINTER(ct.c_float)
ROOT = ct.CFUNCTYPE(ct.c_float, FLOATS, FLOATS)


class Shortlist:
    # set_student and native rollout memory are global to the loaded image.
    _busy = False

    def __init__(self, actor, pin, library, capacity=LIMIT):
        from challenge.agent import Agent

        require(type(actor) is Agent, "expected V7")
        require(type(capacity) is int and 0 <= capacity <= LIMIT, "capacity")
        self.actor, self.params, self.capacity = actor, actor.params, capacity
        require(
            len(self.params) == 59649 and sha256(bytes(self.params)).hexdigest() == pin,
            "wrong V7 parameters",
        )
        self.original = actor.lib.score_samples
        self.calls = self.scores = self.fallbacks = 0
        self.native = None
        if library is not None:
            try:
                lib = ct.CDLL(str(Path(library).resolve(strict=True)))
                native = lib.pp45_v7_samples
                self.bind = lib.set_student
                self.root = ROOT(("pp45_v7_root", lib))
            except (OSError, AttributeError):
                return
            self.bind.argtypes = [FLOATS, ct.c_int]
            self.bind.restype = ct.c_int
            native.argtypes = [ROOT, ct.POINTER(ct.c_int), *self.original.argtypes]
            native.restype = ct.c_int
            self.native = native

    def samples(self, *args):
        from challenge.student import Student

        count, worlds, top = args[6], args[8], args[9]
        values, _, _, features = args[10:]
        require(self.actor.params is self.params and Student.current is self.actor, "model changed")
        if (
            self.native is None
            or features is not None
            or top != 8
            or not 1 < count <= self.capacity
            or not 1 <= worlds <= 128
        ):
            self.fallbacks += 1
            return self.original(*args)
        selected = (ct.c_int * top)(*([-1] * top))
        written = self.native(self.root, selected, *args)
        require(written == count and all(map(math.isfinite, values)), "incomplete V7 batch")
        order = sorted(range(count), key=lambda i: -values[i])[:top]
        require(selected[: len(order)] == order, "wrong native shortlist")
        self.calls += 1
        self.scores += count

    @contextmanager
    def active(self):
        require(not self._busy and self.actor.lib.score_samples is self.original, "already bound")
        with patch.object(Shortlist, "_busy", True):
            if self.native is not None:
                require(self.bind(self.params, len(self.params)) == 1, "V7 binding failed")
            try:
                with patch.object(self.actor.lib, "score_samples", self.samples):
                    yield
            finally:
                if self.native is not None:
                    self.bind(None, len(self.params))
