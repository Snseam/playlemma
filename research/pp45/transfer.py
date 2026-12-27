"""Experimental PP45 bomb decisions. Offline, single process, one rule per policy."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from research.pp45.bonus import View
from compact.policy import Player
from pp45.belief import sample_hands
from pp45.engine import remove

ARCHIVE = Path(__file__).resolve().parents[2] / "projects/pp45"
WEIGHTS = {
    "e7": ("v12_data/imit/e7.bin", "d0b48569860a6edaf0aec18b3af3a30d9c0adf02a837457f2eae5970fb4e7a9f"),
    "v8": ("compact_data/v8-6.bin", "cf2234283c513bd4fa18b71ee6df2d83fd9f82f330846a2127ce89d1da9f63a1"),
}


def check_bonus(bonus):
    if type(bonus) is not int or not 0 <= bonus <= 10:
        raise ValueError("Only PP45 effective bomb points 0..10 are supported")


@lru_cache(maxsize=2)
def network(name):
    relative, digest = WEIGHTS[name]
    path = ARCHIVE / relative
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen weights changed: {name}")
    return Player(path)


@lru_cache(maxsize=512)
def priors(view: View, name="e7"):
    if len(view.actions) == 1:
        return (0.,)
    return tuple(network(name).infer(view, (), 0)[0])


def baseline(view, name="e7"):
    q = priors(view, name)
    return q.index(max(q))


def candidates(view):
    """E7 first, then its best play in each distinct bomb-use category."""
    if len(view.actions) < 2 or not any(m.kind == "bomb" for m in view.actions):
        return (baseline(view),)
    quads = {r for r in view.hand if view.hand.count(r) == 4}
    groups = {}
    q = priors(view)
    for i in sorted(range(len(q)), key=lambda j: -q[j]):
        m = view.actions[i]
        mode = "bomb" if m.kind == "bomb" else "break" if quads.intersection(m.cards) else "save"
        groups.setdefault((mode, m.cards == view.hand), i)
    return tuple(groups.values())


def features(view, ids):
    """One row per alternative relative to E7. No rollouts or value labels."""
    q = priors(view)
    n, k = len(view.hand), view.opp_n
    ranks = [h[0] for h in sample_hands(view.hand, 1, view.history, view.seat)] if k == 1 else []
    context = [n / 15, k / 15, k == 1, k <= 3, view.target is None,
               max(view.hand) / 16, len(set(view.hand)) / n]

    def describe(i):
        m = view.actions[i]
        rest = remove(view.hand, m.cards)
        singles = [r for r in rest if rest.count(r) == 1]
        return [q[i], m.kind == "bomb", m.kind == "four", m.kind == "single",
                not rest, m.rank / 16, len(rest) / 15, len(set(rest)) / 12,
                any(rest.count(r) == 4 for r in rest), len(singles) / 12,
                max(singles, default=0) / 16, min(singles, default=0) / 16,
                sum(r > max(singles, default=16) for r in ranks) / max(1, len(ranks))]

    common = context + describe(ids[0])
    return np.asarray([common + describe(i) for i in ids[1:]], dtype=np.float64)


@dataclass(frozen=True)
class Adapter:
    """A materialized rule-specific scorer. Shared weights stay unchanged."""
    hidden: np.ndarray
    bias: np.ndarray
    output: np.ndarray

    def gains(self, x):
        return 10 * (np.tanh(x @ self.hidden + self.bias) @ self.output)

    def select(self, x):
        gains = self.gains(x)
        i = int(gains.argmax())
        return i + 1 if gains[i] > 0 else 0

    def choose(self, view):
        ids = candidates(view)
        return ids[0] if len(ids) == 1 else ids[self.select(features(view, ids))]


@dataclass(frozen=True)
class Model:
    kind: str
    hidden: np.ndarray
    bias: np.ndarray
    output: np.ndarray
    rule: np.ndarray

    def bind(self, bonus):
        check_bonus(bonus)
        z = (bonus - 10) / 10
        if self.kind == "hyper":
            # Affine hypernetwork. One forward pass generates the output weights.
            return Adapter(self.hidden, self.bias, self.output + z * self.rule)
        if self.kind == "direct":
            # Algebraically identical to adding z as an extra input column.
            return Adapter(self.hidden, self.bias + z * self.rule, self.output)
        raise ValueError(self.kind)

    def export(self):
        return {k: v.tolist() for k, v in vars(self).items() if k != "kind"}

    @classmethod
    def load(cls, kind, values):
        return cls(kind, **{k: np.asarray(v, dtype=np.float64) for k, v in values.items()})


def loss_grad(model, x, z, y):
    """The two MLPs have equal parameter counts. Gains in units of ten points."""
    hyper = model.kind == "hyper"
    bias = model.bias if hyper else model.bias + z[:, None] * model.rule
    output = model.output + z[:, None] * model.rule if hyper else model.output
    h = np.tanh(x @ model.hidden + bias)
    error = (h * output).sum(axis=1) - y
    d = 2 * error[:, None] / len(y)
    back = d * output * (1 - h * h)
    grads = (x.T @ back, back.sum(axis=0), (d * h).sum(axis=0),
             z @ (d * h if hyper else back))
    return float(error @ error / len(y)), grads


def fit(kind, x, z, y, *, seed, width, epochs, batch, rate):
    """Train both the feature encoder and the small rule mapping with Adam."""
    rng = np.random.default_rng(seed)
    model = Model(kind, rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], width)),
                  np.zeros(width), rng.normal(0, .1, width), np.zeros(width))
    params = (model.hidden, model.bias, model.output, model.rule)
    mean, var = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            step += 1
            _, grads = loss_grad(model, x[idx], z[idx], y[idx])
            for p, m, v, g in zip(params, mean, var, grads, strict=True):
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                p -= rate * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
    return model
