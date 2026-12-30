"""An information-set response tree, with a posterior trained on deep self-play."""

from collections import Counter
import numpy as np
from functools import cache
from hashlib import sha256
from pathlib import Path

from . import response

ROOT = Path(__file__).resolve().parent
WIDTH = 208


def check(ok, message):
    if not ok:
        raise ValueError(message)


@cache
def tools():
    from v13.compact import Specialist
    from v13.evidence import evidence
    from v14.inputs import encode, lib
    from v14.player import Agent

    lib()
    return Specialist(), Agent(), encode, evidence


def normalise(counts, logits, floor):
    values = np.exp(logits - logits.max())
    return (1 - floor) * counts * values / (counts @ values) + floor * counts / counts.sum()


def signals(v, hh):
    spec, agent, encode, evidence = tools()
    light = encode(v, hh)
    full = evidence(v, hh)
    context = np.broadcast_to(
        [v.opp_n / 15, len(v.hand) / 15, len(v.history) / 30, float(v.target is None)], (len(hh), 4)
    )
    # Last three columns are fixed experts. Their disagreement is one input
    # to a residual likelihood, independent of a hypothesis's array position.
    out = np.column_stack(
        [
            light,
            full,
            context,
            agent.post.logits(light),
            full @ spec.beta["late" if v.opp_n <= 6 else "early"],
            full[:, 0],
        ]
    )
    check(out.shape == (len(hh), WIDTH) and np.isfinite(out).all(), "invalid range features")
    return out.astype("f4")


@cache
def network():
    p = ROOT / "p3.bin"
    check(sha256(p.read_bytes()).hexdigest() == "85114cee8ce5c73d60504954100df46f3460dbf030c97e5e812cd48ad94bea5e", "incorrect range model")
    w = np.fromfile(p, "<f4")
    dims = [(WIDTH,), (WIDTH, 48), (48,), (48, 24), (24,), (24,), (1,)]
    fields = []
    for d in dims:
        n = int(np.prod(d))
        fields.append(w[:n].reshape(d))
        w = w[n:]
    check(len(w) == 0, "invalid PP45 network length")
    return fields


def score(x):
    skip, a, b, c, d, e, f = network()
    h = np.maximum(x @ a + b, 0.0)
    return np.maximum(h @ c + d, 0.0) @ e + f[0] + x @ skip


def public_support(v):
    if v.opp_n <= 3:
        from v14.player import exact

        return exact(v)
    from gpu.sample_fast import sample_hands

    stock = Counter(sample_hands(v.hand, v.opp_n, v.history, v.seat, 480))
    return tuple(stock), np.fromiter(stock.values(), dtype=np.float64)


class Player:
    signals = staticmethod(signals)

    def __init__(self):
        self.spec, self.agent, *_ = tools()
        network()
        response.leaves()

    def __call__(self, v):
        from compact.nine import finish
        from v12 import deep
        from v11.policy import shortlist
        from v13.player import LOCK

        if len(v.actions) == 1:
            return 0, "forced"
        if v.opp_n > 5:
            return deep.choose(v), "trunk"
        if v.opp_n == 1:
            return self.spec(v), "single_card"
        i = finish(v, True)
        if i is not None:
            return i, "finish"
        with LOCK:
            q = self.agent.root.infer(v, (), 0)[0]
            small = v.opp_n <= 3
            ids = shortlist(v, q, 8 if small else 6, 0.24 if small else 0.205, 0)
            if len(ids) == 1:
                return ids[0], "single"
            hh, c = public_support(v)
            if not hh:
                return ids[0], "no_worlds"
            x = self.signals(v, hh)
            new = normalise(c, 0.92 * score(x).astype(float), 0.035)
            ref = normalise(c, 0.88 * x[:, -1].astype(float), 0.12)
            w = (0.91 * new + 0.09 * ref) if small else (0.64 * new + 0.36 * ref)
            # The entire range at a node must commit to one public response.
            # For longer hands compare the alternative against a fixed roll-out
            # to damp the benefit of a mistaken response model.
            initial, _ = response.evaluate(v, ids, hh, w, 0)
            depth = 2 if small and len(v.hand) <= 8 else 1
            tree, (_, branches) = response.evaluate(v, ids, hh, w, depth)
            alpha = 0.8 if small else 0.52
            u = alpha * tree + (1 - alpha) * initial
            prior = np.asarray([q[j] for j in ids])
            base = initial[:, 0] + 1.65 * initial[:, 1] + (1.30 if small else 2.3) * prior
            value = u[:, 0] + 1.65 * u[:, 1] + (1.30 if small else 2.3) * prior
            i = int(base.argmax())
            j = int(value.argmax())
            if i != j and value[j] - value[i] < (0.025 if small else 0.095):
                return ids[i], "tree_guard"
            if i != j:
                return ids[j], "tree_change"
            return ids[i], "tree_keep" if branches else "unbranched"


@cache
def _player():
    return Player()


def choose(view):
    from v13.player import LOCK

    with LOCK:
        return _player()(view)[0]


def prepare():
    """Warm lazy native dependencies before the release becomes read-only."""
    from v13.evidence import model

    _player()
    model()
