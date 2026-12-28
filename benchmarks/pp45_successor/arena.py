"""Seat-paired play for frozen successor, prior, and specialist strategies."""
from functools import lru_cache, partial

import numpy as np

from . import train
from .design import PAIRS, RULES, SEEDS, deal, prev, sf
from research.pp45.adapt import choose, inputs, situation
from research.pp45.anchored import Policy, WIDTH
from research.pp45.rule_player import _routes
from research.pp45.transfer import candidates
from research.pp45.unseen import offset, shutout
from pp45.player import View

NAMES = ("oldzero", "old1024", "kl4096", "mix", "focus256", "focus1024",
         "all1024", "free1024", "sf", "scratch8192")
SHAPE = (len(RULES), len(PAIRS), len(SEEDS), 2)
FIELDS = ("remaining", "shutout", "bomb", "win_delta")
BONUSES = sorted({r.bomb for r in RULES})


def bank_key(name):
    return {"old1024": "kl1024", "free1024": "sffree1024"}.get(name, name)


def scalar(bank, rule, name, seed):
    """Independent unbatched player, also used for timing."""
    model, event = train.source()
    head = model.bind(rule.bomb)
    if name == "oldzero":
        return Policy(rule.bomb, head, offset(rule, event))
    if name in ("mix", "sf"):
        return train.actor(rule, np.zeros(WIDTH), mix=1. if name == "sf" else sf.MIX)
    w = bank[rule.key, seed, bank_key(name)]
    if name == "scratch8192":
        return partial(choose, bonus=rule.bomb, head=w)
    if name in ("old1024", "kl4096"):
        return Policy(rule.bomb, head, w)
    return train.actor(rule, w)


class Arena:
    def __init__(self):
        bank = train.heads()
        model, event = train.source()
        self.head = model.bind(10)
        self.priors = 10*np.stack([model.bind(r.bomb).output for r in RULES])
        self.prices = np.stack([sf.price(r) for r in RULES])
        self.params = train.network()
        self.shifts = np.stack([offset(r, event) for r in RULES])
        self.weights = np.array([[[bank[r.key, s, bank_key(name)] if name not in
                                   ("oldzero", "mix", "sf") else np.zeros(WIDTH)
                                   for s in SEEDS] for name in NAMES[:-1]] for r in RULES])
        self.weights[:, 0] = self.shifts[:, None, :]
        scratch = [bank[r.key, s, "scratch8192"] for r in RULES for s in SEEDS]
        self.u = np.stack([m.hidden for m in scratch])
        self.c = np.stack([m.bias for m in scratch])
        self.w = np.stack([m.output for m in scratch])
        index = np.arange(len(RULES)*len(NAMES)*len(SEEDS)).reshape(len(RULES), len(NAMES), -1)
        pairs = np.asarray([[NAMES.index(m) for m in pair] for pair in PAIRS])
        # Rule x matchup x downstream retrain x tested player's seat.
        actors = index[:, pairs, :].transpose(0, 1, 3, 2)
        if actors.shape != SHAPE:
            raise ValueError("Incorrect pairing")
        self.players = np.stack((actors.ravel(), actors[..., ::-1].ravel()))
        self.endings = np.repeat([BONUSES.index(r.bomb) for r in RULES], np.prod(SHAPE[1:]))
        self.all = np.arange(len(self.endings))

    def ranking(self, v, ids):
        x = inputs(v, ids, True)
        phi = sf.representation(x, self.head)
        base = self.priors @ phi[:, :self.priors.shape[1]].T
        decomposed = self.prices @ sf.predict(x, self.params)[:, :3].T
        mix = (1-sf.MIX)*(base+self.shifts @ phi.T) + sf.MIX*decomposed
        values = self.weights @ phi.T
        values[:, :3] += base[:, None, None, :]
        values[:, 3:-1] += mix[:, None, None, :]
        values[:, -1] += decomposed[:, None, :]
        specialist = 10*(np.tanh(x @ self.u + self.c[:, None, :])*self.w[:, None, :]).sum(axis=-1)
        all_scores = np.concatenate((values, specialist.reshape(len(RULES), 1, len(SEEDS), -1)), axis=1)
        flat = all_scores.reshape(-1, len(ids)-1)
        return np.asarray(ids)[np.column_stack((np.zeros(len(flat)), flat)).argmax(axis=1)]

    def games(self, start):
        pending = [(start, self.all)]
        while pending:
            state, rows = pending.pop()
            while state.winner is None:
                v = View.from_state(state)
                if situation(v):
                    table = _routes(v)
                    picks = np.asarray([table.evaluate(b)[0] for b in BONUSES])[self.endings[rows]]
                else:
                    ids = candidates(v)
                    if len(ids) == 1:
                        state = state.play(v.actions[ids[0]])
                        continue
                    picks = self.ranking(v, ids)[self.players[v.seat, rows]]
                if np.all(picks == picks[0]):
                    state = state.play(v.actions[picks[0]])
                    continue
                for i in np.unique(picks):
                    pending.append((state.play(v.actions[i]), rows[picks == i]))
                break
            else:
                yield rows, state

    def paired(self, start):
        if not any(map(prev.quad, start.hands)):
            return None
        table = np.empty((len(self.all), len(FIELDS)), dtype="<i2")
        for idx, end in self.games(start):
            if len(idx) == len(self.all):
                return None
            table[idx] = (len(end.hands[1])-len(end.hands[0]), shutout(end),
                          end.bombs[0]-end.bombs[1], int(end.winner == 0))
        left, right = np.moveaxis(table.reshape(*SHAPE, len(FIELDS)), -2, 0)
        diff = left-right
        for j, r in enumerate(RULES):
            diff[j, ..., 1] *= r.extra
            diff[j, ..., 2] *= r.bomb
        return diff if diff.any() else None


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
    return np.asarray(kept, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)
