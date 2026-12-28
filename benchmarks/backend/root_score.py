"""Single-threaded offline adapter for one bound PP45 zero-world root."""

import ctypes as ct
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from benchmarks.backend.doudizhu import require

LIMIT = 4096


def load(path):
    from challenge.student import F, H, I, M

    try:
        score = ct.CDLL(str(Path(path).resolve(strict=True))).pp45_root_v1
    except (OSError, AttributeError):
        return None
    score.argtypes = (
        ct.POINTER(ct.c_float),
        I,
        H,
        H,
        I,
        ct.POINTER(M),
        ct.POINTER(I),
        ct.POINTER(M),
        I,
        ct.POINTER(F),
    )
    score.restype = I
    return score


class RootScore:
    def __init__(self, model, digest, library, capacity=LIMIT):
        from challenge.student import F, I, M, convert, information, pack
        from pp45.engine import DECK

        require(type(capacity) is int and 0 <= capacity <= LIMIT, "capacity")
        require(
            len(model.params) == 59649 and sha256(bytes(model.params)).hexdigest() == digest,
            "wrong root weights",
        )
        self.model, self.params, self.capacity = model, model.params, capacity
        self.F, self.I, self.M = F, I, M
        self.convert, self.pack, self.info = convert, pack, information
        self.deck = pack(DECK)
        self.score = load(library) if library is not None else None
        self.calls = self.scores = self.fallbacks = 0

    def predict(self, view):
        n = len(view.actions)
        require(self.model.params is self.params, "root changed")
        moves = (self.M * n)(*map(self.convert, view.actions))
        output = (self.F * n)()
        hand = self.pack(view.hand)
        pool = self.deck - hand - sum(self.pack(m.cards) for _, m in view.history)
        written = self.score(
            self.params,
            len(self.params),
            hand,
            pool,
            view.opp_n,
            self.convert(view.target),
            (self.I * 8)(*self.info(view)[8:]),
            moves,
            n,
            output,
        )
        require(written == n, "incomplete or invalid root scores")
        self.calls += 1
        self.scores += n
        return list(output)

    @contextmanager
    def active(self):
        from compact.policy import Player
        from v11.policy import Root

        cls = type(self.model)
        require(cls in (Root, Player), "unsupported root type")
        name = "__call__" if cls is Root else "infer"
        original = getattr(cls, name)

        def run(model, view, hands=(), top=7, features=False):
            if (
                model is not self.model
                or self.score is None
                or hands
                or features
                or not (1 < len(view.actions) <= self.capacity)
            ):
                self.fallbacks += 1
                if cls is Root:
                    return original(model, view)
                return original(model, view, hands, top, features)
            q = self.predict(view)
            if cls is Root:
                return q
            ids = sorted(range(len(q)), key=lambda i: -q[i])[:top] if top else ()
            return q, {i: ([], []) for i in ids}, None

        with patch.object(cls, name, run):
            yield
