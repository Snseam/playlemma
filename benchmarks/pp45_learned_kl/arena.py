"""Paired training labels and blind duels with the same frozen PP45 simulator."""
from hashlib import sha256

import numpy as np

from benchmarks.pp45_target_kl.arena import FEATURES, Simulator, components, deal, quad
from .design import BONUSES, PAIRS, base


class Arena(Simulator):
    def __init__(self, weights, left, right):
        # weights: bonus x policy x feature. The last row is always the reference.
        model = base.load()["hyper"]
        self.heads = [model.bind(b) for b in BONUSES]
        if (weights.shape[::2] != (len(BONUSES), base.WIDTH)
                or left.shape != right.shape or not np.isfinite(weights).all()):
            raise ValueError("Invalid arena inputs")
        self.weights = np.pad(weights, ((0, 0), (0, 1), (0, 0)))
        self.shape = (len(BONUSES), *left.shape, 2)
        table = np.stack((left, right), axis=-1)
        if table.min() < 0 or table.max() > weights.shape[1]:
            raise ValueError("Invalid player index")
        offsets = np.arange(len(BONUSES)).reshape((-1,) + (1,) * table.ndim)
        actors = offsets * self.weights.shape[1] + table
        self.rows = np.stack([actors.ravel(), actors[..., ::-1].ravel()])
        self.bonus = np.broadcast_to(offsets, self.shape).ravel()
        self.all = np.arange(len(self.bonus))

    @classmethod
    def teaching(cls, weights):
        ids = np.arange(np.prod(weights.shape[1:-1])).reshape(weights.shape[1:-1])
        return cls(weights.reshape(len(BONUSES), -1, base.WIDTH), ids, np.full_like(ids, ids.size))

    @classmethod
    def duels(cls, weights, modes):
        count = weights.shape[2]
        ids = {m: i * count + np.arange(count) for i, m in enumerate(modes)}
        ids["reference"] = np.full(count, count * len(modes))
        left, right = (np.stack([ids[p[i]] for p in PAIRS]) for i in (0, 1))
        return cls(weights.reshape(len(BONUSES), -1, base.WIDTH), left, right)

    def paired(self, state):
        if not any(map(quad, state.hands)):
            return None
        table = np.empty((len(self.all), len(FEATURES)), dtype="<i2")
        for indices, end in self.games(state):
            if len(indices) == len(self.all):
                return None
            table[indices] = components(end, 0, 1)
        first, second = np.moveaxis(table.reshape(*self.shape, len(FEATURES)), -2, 0)
        delta = first - second
        delta[..., 2] *= np.asarray(BONUSES, dtype="<i2").reshape((-1,) + (1,) * (delta.ndim - 2))
        return delta if delta.any() else None


def blocks(span, excluded):
    first, n = span
    if any(k < first or k >= first+n for k in excluded):
        raise ValueError("Exclusion outside the deal range")
    for start in range(first, first+n, 2048):
        yield [k for k in range(start, min(first+n, start+2048)) if k not in excluded]


def trace(keys, rows):
    result = sha256(keys.astype("<i4").tobytes())
    result.update(rows.astype("<i2").tobytes())
    return result.hexdigest()
