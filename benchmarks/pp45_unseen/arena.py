"""Head-to-head PP45 games. Only pool trajectories up to the first different action."""
from functools import lru_cache

import numpy as np

from benchmarks.pp45_adapt.calibrate import design
from benchmarks.pp45_adapt.train import quad
from research.pp45.adapt import choose, inputs, situation
from research.pp45.anchored import Policy
from research.pp45.rule_player import _routes
from research.pp45.transfer import candidates
from research.pp45.unseen import offset, shutout
from pp45.engine import deal
from pp45.player import View
from . import train
from .design import PAIRS, RULES, SEEDS, SOURCE, SCRATCH

SHAPE = (len(RULES), len(PAIRS), len(SEEDS), 2)
FIELDS = ("remaining", "shutout", "bomb", "win_delta")


class Arena:
    def __init__(self):
        models = train.load()
        heads = train.heads()
        event = train.event()
        self.rankers, self.residuals, self.points = [], [], []
        index = {}
        for j, r in enumerate(RULES):
            for name, model in (("old", models["hyper"].bind(SOURCE.bomb)),
                                ("direct", models["direct"].bind(r.bomb)),
                                ("hyper", models["hyper"].bind(r.bomb))):
                index[j, name] = np.full(len(SEEDS), len(self.rankers))
                self.rankers.append(model)
                self.points.append(10 if name == "old" else r.bomb)
            for n in SCRATCH:
                name = "scratch"+str(n)
                index[j, name] = np.arange(len(SEEDS)) + len(self.rankers)
                self.rankers.extend(heads[r.key, s, name] for s in SEEDS)
                self.points.extend([r.bomb]*len(SEEDS))
        self.bias = np.stack([h.bias for h in self.rankers])
        self.output = np.stack([h.output for h in self.rankers])
        self.hidden = np.stack([np.pad(h.hidden, ((0, 47-len(h.hidden)), (0, 0))) for h in self.rankers])
        self.base = self.rankers[2]
        self.prior, self.weights = [], []
        for j, r in enumerate(RULES):
            for name in ("zero", "kl256", "kl1024", "kl4096", "free256", "free1024"):
                index[j, name] = len(self.points) + np.arange(len(SEEDS))
                for s in SEEDS:
                    w = offset(r, event) if name == "zero" else heads[r.key, s, name]
                    self.residuals.append(Policy(r.bomb, models["hyper"].bind(r.bomb), w))
                    self.prior.append(index[j, "hyper"][0])
                    self.weights.append(w)
                    self.points.append(r.bomb)
        self.weights = np.stack(self.weights)
        self.points = np.asarray(self.points)
        actors = np.array([[[index[j, a], index[j, b]] for a, b in PAIRS]
                           for j in range(len(RULES))]).transpose(0, 1, 3, 2)
        if actors.shape != SHAPE:
            raise ValueError("Invalid matchup layout")
        self.rows = np.stack([actors.ravel(), actors[..., ::-1].ravel()])
        self.all = np.arange(self.rows.shape[1])
        self.ending = np.where(self.points == 10, 1, 0)
        if not set(self.points).issubset({5, 10}):
            raise ValueError("Unknown ending solver")

    def act(self, v, i):
        """Unbatched policy used for independent replay and timing."""
        if i < len(self.rankers):
            return choose(v, int(self.points[i]), self.rankers[i])
        return self.residuals[i-len(self.rankers)](v)

    def ranking(self, v, ids):
        x = inputs(v, ids, True)
        h = np.tanh(x @ self.hidden + self.bias[:, None, :])
        raw = 10 * (h * self.output[:, None, :]).sum(axis=2)
        # Every hypernetwork materialization has the same hidden features.
        phi, _ = design(self.base, x)
        adjusted = raw[self.prior] + self.weights @ phi.T
        gains = np.vstack((raw, adjusted))
        picks = np.column_stack((np.zeros(len(gains)), gains)).argmax(axis=1)
        return np.asarray(ids)[picks]

    def games(self, start):
        pending = [(start, self.all)]
        while pending:
            state, which = pending.pop()
            while state.winner is None:
                v = View.from_state(state)
                if situation(v):
                    table = _routes(v)
                    actions = np.asarray([table.evaluate(b)[0] for b in (5, 10)])[self.ending]
                else:
                    ids = candidates(v)
                    if len(ids) == 1:
                        state = state.play(v.actions[ids[0]])
                        continue
                    actions = self.ranking(v, ids)
                picks = actions[self.rows[v.seat, which]]
                if np.all(picks == picks[0]):
                    state = state.play(v.actions[picks[0]])
                    continue
                for i in np.unique(picks):
                    pending.append((state.play(v.actions[i]), which[picks == i]))
                break
            else:
                yield which, state

    def paired(self, start):
        # Without a quad, no ranker or bonus-sensitive terminal choice can differ.
        if not any(map(quad, start.hands)):
            return None
        table = np.empty((len(self.all), len(FIELDS)), dtype="<i2")
        for ids, end in self.games(start):
            if len(ids) == len(self.all):
                return None
            table[ids] = (len(end.hands[1])-len(end.hands[0]), shutout(end),
                          end.bombs[0]-end.bombs[1], int(end.winner == 0))
        left, right = np.moveaxis(table.reshape(*SHAPE, len(FIELDS)), -2, 0)
        delta = left - right
        for j, rule in enumerate(RULES):
            delta[j, ..., 1] *= rule.extra
            delta[j, ..., 2] *= rule.bomb
        return delta if delta.any() else None


@lru_cache(maxsize=1)
def simulator():
    return Arena()


def play(keys):
    engine = simulator()
    kept, rows = [], []
    for k in keys:
        row = engine.paired(deal(k))
        if row is not None:
            kept.append(k)
            rows.append(row)
    shape = (len(rows), *SHAPE[:-1], len(FIELDS))
    return np.array(kept, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)
