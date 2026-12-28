"""Share identical trajectories while preserving each deal, matchup and swapped seat."""
from functools import lru_cache

import numpy as np

from benchmarks.pp45_adapt.breakdown import components
from benchmarks.pp45_adapt.train import quad
from benchmarks.pp45_kl.duel import Matches as Simulator
from pp45.engine import deal
from .train import BONUSES, PAIRS, PLAYERS, SEEDS, WIDTH, load, read

SHAPE = (len(BONUSES), len(PAIRS), len(SEEDS), 2)
FEATURES = ("remaining", "shutout", "bombs", "win_delta")


def policies():
    groups = {(g["bonus"], g["seed"]): g["weights"] for g in read()}
    return np.array([[[groups[b, seed][m] for seed in SEEDS] for m in PLAYERS[:-1]]
                     for b in BONUSES])


class Matches(Simulator):
    def __init__(self):
        model = load()["hyper"]
        self.heads = [model.bind(b) for b in BONUSES]
        trained = policies().reshape(len(BONUSES), -1, WIDTH)
        self.weights = np.pad(trained, ((0, 0), (0, 1), (0, 0)))
        bonus, pair, run, left_seat = np.indices(SHAPE)
        players = np.asarray([[PLAYERS.index(m) for m in p] for p in PAIRS])
        # The final zero residual is the untrained reference shared by all runs.
        self.rows = []
        for seat in (0, 1):
            player = players[pair, (left_seat != seat).astype(int)]
            row = np.where(player == len(PLAYERS) - 1, len(trained[0]), player * len(SEEDS) + run)
            self.rows.append((bonus * self.weights.shape[1] + row).ravel())
        self.rows = np.stack(self.rows)
        self.bonus = bonus.ravel()
        self.all = np.arange(len(self.bonus))

    def paired(self, state):
        if not any(map(quad, state.hands)):
            return None
        table = np.empty((len(self.all), len(FEATURES)), dtype="<i2")
        for ids, end in self.games(state):
            if len(ids) == len(self.all):
                return None
            table[ids] = components(end, 0, 1)
        # Seat-zero net reverses sign when the tested player sits second.
        # The same subtraction for the win indicator gives left wins minus one.
        first, second = np.moveaxis(table.reshape(*SHAPE, len(FEATURES)), -2, 0)
        values = first - second
        values[..., 2] *= np.asarray(BONUSES, dtype="<i2")[:, None, None]
        return values if values.any() else None


@lru_cache(maxsize=1)
def matches():
    return Matches()


def chunk(spec):
    first, count = spec
    keys, rows = [], []
    simulator = matches()
    for seed in range(first, first + count):
        result = simulator.paired(deal(seed))
        if result is not None:
            keys.append(seed)
            rows.append(result)
    return np.asarray(keys, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(
        len(rows), *SHAPE[:-1], len(FEATURES))
