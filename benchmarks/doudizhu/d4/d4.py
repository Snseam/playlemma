"""D2 bid and temporal policy, with an additional posterior-weighted endgame review."""

from functools import cache
import ctypes as ct
import numpy as np

from benchmarks.doudizhu import hyper
from . import core, d2, native, yomi

NAME = "组合D4余牌推断"
EXTRA = ("d2.py", "native.py", "yomi.py", "query.cpp")


def artifacts():
    yomi.weights()
    return {**d2.artifacts(), "external/Yomi-FTT-1.0": yomi.SHA}


@cache
def solver():
    model = core.v9()
    lib = native.library("query.cpp")
    lib.ddz_v9_load.argtypes = [ct.c_char_p]
    lib.ddz_v9_load.restype = native.INT
    core.check(lib.ddz_v9_load(str(model.WEIGHTS).encode()) == 1, "query weights")
    p, i = native.P, native.INT
    lib.query.argtypes = [p, p, i, p, i, p, i, p, i, p, p]
    lib.query.restype = i
    return lib


def pack(history):
    v9 = core.v9()
    a = np.zeros((len(history), 20), dtype=np.int8)
    for i, (s, m) in enumerate(history):
        n = len(m.cards)
        run = n // v9.WIDTHS[m.kind] if m.kind in v9.WIDTHS else int(n > 0)
        a[i, :5] = s, v9.KIND_TO_ID[m.kind], m.rank, n, run
        for r in m.cards:
            a[i, 5 + r] += 1
    return a


def evaluate(v, ids, worlds, budget):
    a = np.asarray(worlds)
    core.check(a.dtype == np.uint8 and a.shape == (len(a), 2, 15) and a.flags.c_contiguous, "world format")
    meta = np.array([v.seat, v.landlord, v.bid, *v.counts], dtype=np.int32)
    cards = np.array([np.bincount(c, minlength=15) for c in (v.hand, v.bottom)], np.uint8)
    history = pack(v.history)
    actions = pack([(v.seat, v.actions[j]) for j in ids])
    score = np.zeros((len(a), len(ids)), dtype=np.int32)
    exact = np.zeros_like(score)
    code = solver().query(
        meta.ctypes.data,
        cards.ctypes.data,
        len(history),
        history.ctypes.data,
        len(ids),
        actions.ctypes.data,
        len(a),
        a.ctypes.data,
        budget,
        score.ctypes.data,
        exact.ctypes.data,
    )
    core.check(code == 0, f"posterior search error {code}")
    return score, exact


def advise(v, z):
    # Avoid ranking incomplete actions: keep D2 when its first token needs
    # a wing/length choice, and compare only uniquely decodable tokens.
    groups = {}
    for i, m in enumerate(v.actions):
        groups.setdefault(hyper.tokens(m)[0], []).append(i)
    tokens = sorted(groups, key=lambda t: (-z[t], t))
    top = tokens[0]
    total = sum(v.counts)
    if len(groups[top]) != 1:
        return None
    cap = 3.6 if total <= 14 else 2.35
    choices = [i for i in tokens if z[top] - z[i] <= cap and len(groups[i]) == 1][:4]
    if len(choices) < 2:
        return None
    n = 80 if total <= 14 else (48 if total <= 18 else 32)
    cards = yomi.sample(v, n)
    unique, inverse = np.unique(cards.reshape(n, 30), axis=0, return_inverse=True)
    scores, exact = evaluate(
        v,
        [groups[i][0] for i in choices],
        np.ascontiguousarray(unique.reshape(-1, 2, 15)),
        4000 if total <= 18 else 1500,
    )
    scores = scores[inverse.ravel()]
    win = (scores > 0).astype(float)
    mult = 2 ** sum(m.kind in ("bomb", "rocket") for _, m in v.history)
    net = np.clip(scores / (2 * v.bid * mult), -4, 4)
    val = win + 0.13 * net
    prior = 0.042 if total <= 14 else (0.070 if total <= 18 else 0.10)
    delta = val - val[:, :1]
    gain = delta.mean(0) - 0.78 * delta.std(0, ddof=1) / np.sqrt(n)
    gain -= prior * (z[top] - z[choices])
    gain -= 0.032 + 0.035 * (1 - exact.mean())
    gain[(win.mean(0) - win[:, 0].mean()) < -0.015] = -np.inf
    gain[0] = 0.0
    return choices[int(gain.argmax())], top, float(exact.mean())


class Search(d2.Fusion):
    def step(self, local, glob, pos):
        v = self.review
        logits = super().step(local, glob, pos)
        if v is None or sum(v.counts) > 20:
            return logits
        info = advise(v, logits)
        if info is not None:
            token, top, exact = info
            self.reason = ("ab_" if exact == 1 else "mixed_") + ("keep" if top == token else "change")
            if token != top:
                logits[token] = logits.max() + 1
        return logits


class Player(d2.Player):
    def __init__(self):
        hyper.weights()
        yomi.weights()
        solver()
        self.actor = Search()
