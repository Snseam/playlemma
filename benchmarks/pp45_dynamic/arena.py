"""Reuse PP45's frozen shared-prefix simulator with new, explicitly paired players."""
from functools import lru_cache

import numpy as np

from benchmarks.pp45_adapt.breakdown import components
from benchmarks.pp45_adapt.train import quad
from benchmarks.pp45_kl.duel import Matches as FrozenMatches
from research.pp45.anchored import WIDTH
from pp45.engine import deal
from .train import BONUSES, MODES, SEEDS, load, read

PAIRS = (("dynamic", "fixed"), ("dynamic", "shuffled"), ("reverse", "fixed"),
         ("shuffled", "fixed"), *((mode, "reference") for mode in MODES))
NAMES = tuple(f"{a}_vs_{b}" for a, b in PAIRS)
R = len(SEEDS)
SHAPE = (len(BONUSES), len(PAIRS), R, 2)
FEATURES = ("remaining", "shutout", "bombs", "win_delta")


class Matches(FrozenMatches):
    def __init__(self):
        model = load()["hyper"]
        self.heads = [model.bind(b) for b in BONUSES]
        runs = {(r["bonus"], r["mode"], r["seed"]): r["weights"] for r in read()}
        self.weights = np.asarray([[runs[b, m, s] for m in MODES for s in SEEDS] +
                                   [np.zeros(WIDTH)] for b in BONUSES])
        # Index into the parent's flattened logits for each (bonus, pair, run, seat).
        bonus, pair, repeat, left = np.indices(SHAPE)
        ids = np.asarray([[(*MODES, "reference").index(m) for m in p] for p in PAIRS])
        rows = []
        for seat in (0, 1):
            actor = ids[pair, (left != seat).astype(int)]
            row = actor * R + np.where(actor == len(MODES), 0, repeat)
            rows.append((bonus * self.weights.shape[1] + row).ravel())
        self.rows = np.stack(rows)
        self.bonus = bonus.ravel()
        self.all = np.arange(len(self.bonus))

    def paired(self, start):
        if not any(map(quad, start.hands)):
            return None
        paths = list(self.games(start))
        if len(paths) == 1:
            return None
        table = np.empty((self.all.size, len(FEATURES)), dtype="<i2")
        for keys, end in paths:
            # Bonus=1 exposes the net count of effective bombs. Score later at the actual b.
            table[keys] = components(end, 0, 1)
        # Subtract seat zero's score when the left player sits on the other side.
        # For wins this equals the number of wins in the two games minus one.
        a, b = np.moveaxis(table.reshape(*SHAPE, len(FEATURES)), -2, 0)
        values = a - b
        values[..., 2] *= np.asarray(BONUSES, dtype="<i2")[:, None, None]
        return values if values.any() else None


@lru_cache(maxsize=1)
def matches():
    return Matches()


def chunk(spec):
    first, n = spec
    seeds, rows = [], []
    for seed in range(first, first + n):
        item = matches().paired(deal(seed))
        if item is not None:
            seeds.append(seed)
            rows.append(item)
    shape = (len(rows), *SHAPE[:-1], len(FEATURES))
    return np.asarray(seeds, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)
