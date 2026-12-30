"""P8 checks close opening decisions against a second rollout and a learned payoff."""

import ctypes as ct
from functools import cache
from hashlib import sha256
from pathlib import Path
import platform
import numpy as np
from .. import p3
from ..p3 import check, native
from . import payoff

ROOT = Path(__file__).resolve().parents[3] / "projects/pp45"


def second_roller():
    from v12.accelerator import Fast

    # Load an isolated copy so this model cannot overwrite the baseline's weights.
    player = Fast()
    lib = native.library(ROOT / "v12/accelerator.cpp", ["-DP8_SECOND=1"])
    for name in ("fast11_init", "fast11_evaluate", "fast11_values"):
        getattr(lib, name).argtypes = getattr(player.lib, name).argtypes
    w = payoff.read("p4.bin", "de05cabbb09346064e8bc8e309e772fcbe3c1fe2a7fc583182a58595368b085a")
    check(len(w) == 27265 and lib.fast11_init(w.ctypes.data_as(ct.POINTER(ct.c_float)), len(w)) == 1,
          "invalid alternative continuation")
    player.lib = lib
    return player


@cache
def engines():
    from v12.accelerator import Fast
    from challenge.student import I, H, M
    from v13.evidence import model
    from v12 import deep

    # Neither instance shares weights or a cache with the benchmark policies.
    flags = ["-fno-math-errno"]
    if platform.machine() in {"x86_64", "AMD64"}:
        flags.insert(0, "-mprefer-vector-width=512")
    fast = native.library(ROOT / "v14/history.cpp", flags)
    f = Fast()
    for name in ("fast11_evaluate", "fast11_values", "fast11_init"):
        getattr(fast, name).argtypes = getattr(f.lib, name).argtypes
    f.lib = fast
    _, root, roller, post = model()
    spec = deep.spec()["matches"][0]["first"]
    check(
        sha256((ROOT / spec["roller"]).read_bytes()).hexdigest() == spec["roller_sha"] and len(roller) == 27265,
        "unexpected continuation",
    )
    check(
        fast.fast11_init(roller.ctypes.data_as(ct.POINTER(ct.c_float)), len(roller)) == 1,
        "failed to initialize continuation",
    )
    head = [I, ct.POINTER(I), ct.POINTER(M), I, ct.POINTER(H), I]
    fast.signals.argtypes = [*head, native.P]
    lib = native.library(ROOT / "v13/features.cpp", flags)
    lib.evidence.argtypes = [*head, native.P, native.P, native.P]
    return f, lib, root, roller, post


def signals(v, hh):
    from v11.posterior import features
    from v12.reverse import history
    from challenge.student import H, pack

    spec, agent, *_ = p3.tools()
    f, lib, r, roller, post = engines()
    n = len(hh)
    parts = np.zeros((n, 48), "f4")
    raw = np.empty((n, 24))
    a, h = history(v.history)
    head = (v.seat, a, h, len(v.history), (H * n)(*map(pack, hh)), n)
    check(f.lib.signals(*head, parts.ctypes.data) == n, "historical play")
    check(
        lib.evidence(*head, r.ctypes.data, roller.ctypes.data, raw.ctypes.data) == n, "historical evidence"
    )
    feat = features(v, hh)
    light = np.column_stack([feat, parts])
    full = np.column_stack([post.logits(feat), raw])
    context = np.broadcast_to(
        [v.opp_n / 15, len(v.hand) / 15, len(v.history) / 30, float(v.target is None)], (n, 4)
    )
    x = np.column_stack(
        [
            light,
            full,
            context,
            agent.post.logits(light),
            full @ spec.beta["late" if v.opp_n <= 6 else "early"],
            full[:, 0],
        ]
    )
    check(x.shape == (n, p3.WIDTH) and np.isfinite(x).all(), "incomplete posterior")
    return x.astype("f4")


def priors(v):
    opening = not v.history
    late = v.opp_n == 6
    return (
        576 if opening or late else 544,
        0.88 if late else 0.80,
        6.0 if opening else (2.0 if late else 4.5),
        1.8 if opening else 2.0,
    )


def weights(agent, v, hh, power):
    if not v.history or v.opp_n == 15:
        return np.full(len(hh), 1 / len(hh))
    return np.array(agent.old.weights(v, hh, power, 0.12)) / len(hh)


def compare(raw, root, prior, bonus, w):
    utility = raw[:, 0] + bonus * raw[:, 1]
    value = utility @ w + prior * root
    i = max(range(len(root)), key=lambda k: (value[k], root[k]))
    d = utility[i] - utility
    noise = np.linalg.norm((d - (d @ w)[:, None]) * w, axis=1)
    return i, value, noise


def weighted_gap(utility, j, i, weights):
    delta = utility[j] - utility[i]
    mean = delta @ weights
    se = np.linalg.norm(weights * (delta - mean))
    return mean, se


class Player(p3.Player):
    signals = staticmethod(signals)

    def __init__(self):
        super().__init__()
        self.fast = engines()[0]
        self.other = second_roller()
        payoff.engine()
        payoff.networks()

    def __call__(self, v):
        from compact.nine import finish
        from v13.player import LOCK

        if v.opp_n <= 5 or len(v.actions) == 1:
            return super().__call__(v)
        i = finish(v, True)
        if i is not None:
            return i, "finish"
        with LOCK:
            q = self.agent.root.infer(v, (), 0)[0]
            return self.early(v, q)

    def early(self, v, q):
        from gpu.sample_fast import sample_hands
        from v11.policy import shortlist

        n, power, prior, bonus = priors(v)
        core_ids = shortlist(v, q, 6, 0.205, 0)
        ids = shortlist(v, q, 8, 0.235, 0)
        if len(ids) < 2:
            return ids[0], "single"
        hh = sample_hands(v.hand, v.opp_n, v.history, v.seat, n)
        if not hh:
            return ids[0], "no_worlds"
        w = weights(self.agent, v, hh, power)
        ref = np.asarray(self.fast.evaluate(v, ids, hh), float)
        root = np.array([q[j] for j in ids])
        m = len(core_ids)
        i, val, se = compare(ref[:m], root[:m], prior, bonus, w)
        x = ref @ w
        score = x[:, 0] + prior * root
        # Only review near-ties or different preferences between raw score
        # and chance of finishing first. Permit a wider move to qualify.
        utility = score + bonus * x[:, 1]
        outside = any(utility[j] > utility[i] - 0.10 for j in range(m, len(ids)))
        close = any(val[i] - val[j] < 0.11 + 1.20 * se[j] for j in range(m) if j != i)
        if not (close or outside or int(score.argmax()) != i):
            return ids[i], "clear"
        subset = [i] + sorted(
            [j for j in range(len(ids)) if j != i], key=lambda j: -(score[j] + 1.1 * x[j, 1])
        )[:3]
        trials = [ids[j] for j in subset]
        a = ref[subset]
        b = np.asarray(self.other.evaluate(v, trials, hh), float)
        pred = payoff.predict(payoff.features(v, trials, hh, a, b)).astype(float)
        raw = 0.45 * a + 0.55 * b
        points = 0.50 * raw[:, 0] + 0.50 * pred[:, :, 0]
        sign = 0.50 * raw[:, 1] + 0.50 * (2 * pred[:, :, 1] - 1)
        # Penalise losses over 10, without allowing variance alone to buy a
        # switch. Require positive paired utility in both rollout mixtures.
        loss = np.maximum(-a[:, 0] - 10, 0) + np.maximum(-b[:, 0] - 10, 0)
        metric = points + 2.4 * sign - 0.04 * loss
        adjust = 0.82 * prior * (root[subset] - root[i])
        best, edge = 0, 0.0
        for j in range(1, len(subset)):
            gain, noise = weighted_gap(metric, j, 0, w)
            ds = (sign[j] - sign[0]) @ w
            dn = (points[j] - points[0]) @ w
            aa = (a[j] - a[0]) @ w
            bb = (b[j] - b[0]) @ w
            a_adv = aa[0] + 2.4 * aa[1] + adjust[j]
            b_adv = bb[0] + 2.4 * bb[1] + adjust[j]
            if dn < 0.012 or ds < -0.006 or min(a_adv, b_adv) < -0.20 or b_adv <= 0:
                continue
            increase = gain + adjust[j] - 0.34 * noise - 0.12 * abs(a_adv - b_adv) - 0.043
            if increase > edge:
                best, edge = j, increase
        return trials[best], "dual_change" if best else "dual_keep"


@cache
def _player():
    return Player()


def choose(view):
    from v13.player import LOCK

    with LOCK:
        return _player()(view)[0]


def prepare():
    """Load the fixed parameters and precompile native libraries before serving."""
    _player()
