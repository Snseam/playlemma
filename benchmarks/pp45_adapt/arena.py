"""Matched PP45 games. Simulate shared prefixes once and retain per-deal differences."""
from functools import lru_cache

import numpy as np

from benchmarks.pp45_transfer.data import scores
from research.pp45.adapt import BASE, EXTRA, initial, inputs, situation
from research.pp45.rule_player import _routes
from research.pp45.transfer import baseline, candidates
from pp45.engine import deal
from pp45.player import View
from .train import BONUSES, BUDGETS, KINDS, REFERENCE, REPEATS, key, load, quad, trained

OPPONENTS = ("zero", "v8")
ARMS = ("zero", *(f"{k}-{n}" for k in KINDS for n in BUDGETS), f"scratch-{REFERENCE}")
SHAPE = (len(BONUSES), len(ARMS), len(REPEATS))
N = int(np.prod(SHAPE))


def heads():
    all_heads = trained()
    models = load()
    out = []
    for b in BONUSES:
        for arm in ARMS:
            for seed in REPEATS:
                if arm == "zero":
                    out.append(initial(models, arm, b, seed))
                else:
                    kind, n = arm.split("-")
                    out.append(all_heads[key(kind, b, seed, int(n))])
    return out


class Arena:
    def __init__(self):
        self.players = heads()
        self.bonus = np.repeat(BONUSES, SHAPE[1] * SHAPE[2])
        self.zero = np.arange(0, N, SHAPE[1] * SHAPE[2]).repeat(SHAPE[1] * SHAPE[2])
        self.all = np.arange(N)
        self.u = np.stack([np.pad(h.hidden, ((0, BASE + EXTRA - len(h.hidden)), (0, 0)))
                           for h in self.players])
        self.bias = np.stack([h.bias for h in self.players])
        self.out = np.stack([h.output for h in self.players])

    def ranking(self, v, ids):
        x = inputs(v, ids, True)
        h = np.tanh(x @ self.u + self.bias[:, None, :])
        gains = (h * self.out[:, None, :]).sum(axis=-1)
        picks = np.argmax(np.column_stack((np.zeros(N), gains)), axis=1)
        return np.asarray(ids)[picks]

    def games(self, start, seat, opponent):
        """One terminal state per assignment of rule, arm and training seed."""
        endings = [None] * N
        pending = [(start, self.all)]
        while pending:
            s, which = pending.pop()
            while s.winner is None:
                v = View.from_state(s)
                if situation(v):
                    table = _routes(v)
                    moves = {b: table.evaluate(b)[0] for b in np.unique(self.bonus[which]).tolist()}
                    actions = np.array([moves[b] for b in self.bonus[which]])
                elif v.seat != seat and opponent == "v8":
                    s = s.play(v.actions[baseline(v, "v8")])
                    continue
                else:
                    ids = candidates(v)
                    if len(ids) == 1:
                        s = s.play(v.actions[ids[0]])
                        continue
                    keys = which if v.seat == seat else self.zero[which]
                    actions = self.ranking(v, ids)[keys]
                if np.all(actions == actions[0]):
                    s = s.play(v.actions[actions[0]])
                    continue
                for i in np.unique(actions):
                    pending.append((s.play(v.actions[i]), which[actions == i]))
                break
            else:
                for i in which:
                    endings[i] = s
        return endings

    def paired(self, start):
        # Net gain, win indicator gain and changed trajectory, summed over seats.
        # A player who never held a quad cannot ever use a different reranker.
        totals = np.zeros((len(OPPONENTS), *SHAPE, 3), dtype=np.int16)
        for seat in (0, 1):
            if not quad(start.hands[seat]):
                continue
            for j, opponent in enumerate(OPPONENTS):
                ends = self.games(start, seat, opponent)
                for i, b in enumerate(BONUSES):
                    first = i * SHAPE[1] * SHAPE[2]
                    ref = ends[first]
                    net = scores(ref, b)[seat]
                    win = int(ref.winner == seat)
                    table = totals[j, i].reshape(-1, 3)
                    for k, s in enumerate(ends[first:first + len(table)]):
                        if s is not ref:
                            table[k] += (scores(s, b)[seat] - net,
                                         int(s.winner == seat) - win, s.history != ref.history)
        return totals


@lru_cache(maxsize=1)
def arena():
    return Arena()


def chunk(spec):
    # Unchanged deals have zero paired difference in every cell. Keep their
    # multiplicity in the denominator and bootstrap, not millions of zero rows.
    first, count = spec
    rows, indices = [], []
    for seed in range(first, first + count):
        state = deal(seed)
        if not any(map(quad, state.hands)):
            continue
        values = arena().paired(state)
        if np.any(values):
            rows.append(values)
            indices.append(seed)
    shape = (len(rows), len(OPPONENTS), *SHAPE, 3)
    return np.asarray(indices, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)
