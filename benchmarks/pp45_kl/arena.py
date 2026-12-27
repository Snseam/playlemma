"""Seat-paired evaluation. Share trajectories only while legal moves agree."""
from functools import lru_cache

import numpy as np

from benchmarks.pp45_adapt import train as old
from benchmarks.pp45_adapt.breakdown import components
from benchmarks.pp45_adapt.calibrate import PENALTIES, design
from benchmarks.pp45_adapt.followup import bank, freeze_plan
from research.pp45.adapt import inputs, situation
from research.pp45.anchored import log_policy
from research.pp45.rule_player import _routes
from research.pp45.transfer import baseline, candidates
from pp45.engine import deal
from pp45.player import View
from .train import BETAS, BONUSES, SEEDS, load, records

OPPONENTS = ("reference", "v8")
RL = tuple(f"beta-{b}" for b in BETAS)
ARMS = (*RL, "previous-full", "previous-ridge")
R = len(SEEDS)
STRIDE = 1 + len(ARMS) * R
SIZE = len(BONUSES) * STRIDE
FIELDS = ("net", "win", "remaining", "shutout", "bombs", "changed")


class Arena:
    def __init__(self):
        if R != len(old.REPEATS):
            raise ValueError("Control repeat count mismatch")
        runs = {(r["bonus"], r["beta"], r["first"]): r["weights"] for r in records()}
        trained = old.trained()
        penalty = freeze_plan()["penalty"]
        model = load()["hyper"]
        self.heads = [model.bind(b) for b in BONUSES]
        self.rl = np.array([[runs[b, beta, seed] for beta in BETAS for seed in SEEDS]
                            for b in BONUSES])
        self.ridge = np.stack([bank(b)[1][PENALTIES.index(penalty)] for b in BONUSES])
        self.full = [[trained[old.key("tuned", b, s, 1024)] for s in old.REPEATS] for b in BONUSES]
        self.reference = np.arange(0, SIZE, STRIDE)
        self.all = np.arange(SIZE)

    def ranking(self, v, ids):
        # The residual uses the same design matrix at train and evaluation time.
        x = inputs(v, ids, True)
        phi, _ = design(self.heads[0], x)
        ref = np.stack([h.gains(x[:, :33]) for h in self.heads])
        full = np.array([[h.gains(x) for h in row] for row in self.full])
        gains = np.concatenate((ref[:, None, :], ref[:, None, :] + self.rl @ phi.T,
                                full, ref[:, None, :] + self.ridge @ phi.T), axis=1)
        logits = np.pad(gains, ((0, 0), (0, 0), (1, 0)))
        return np.asarray(ids)[logits.argmax(axis=-1).ravel()], logits

    def games(self, initial, seat, opponent, drift):
        endings = [None] * SIZE
        pending = [(initial, self.all)]
        while pending:
            s, which = pending.pop()
            while s.winner is None:
                v = View.from_state(s)
                if situation(v):
                    table = _routes(v)
                    picks = np.asarray([table.evaluate(b)[0] for b in BONUSES])[which // STRIDE]
                elif v.seat != seat and opponent == "v8":
                    s = s.play(v.actions[baseline(v, "v8")])
                    continue
                else:
                    ids = candidates(v)
                    if len(ids) == 1:
                        s = s.play(v.actions[ids[0]])
                        continue
                    choices, logits = self.ranking(v, ids)
                    indices = which if v.seat == seat else self.reference[which // STRIDE]
                    picks = choices[indices]
                    # Measure all learned distributions on exactly the same reference
                    # states, once per player, only on the reference vs reference path.
                    if v.seat == seat and opponent == "reference":
                        present = which[which % STRIDE == 0] // STRIDE
                        if len(present):
                            logs = log_policy(logits[present, :1 + len(RL) * R])
                            kl = (np.exp(logs[:, 1:]) * (logs[:, 1:] - logs[:, :1])).sum(axis=-1)
                            drift[present, 0] += 1
                            drift[present, 1:] += kl
                if np.all(picks == picks[0]):
                    s = s.play(v.actions[picks[0]])
                    continue
                for i in np.unique(picks):
                    pending.append((s.play(v.actions[i]), which[picks == i]))
                break
            else:
                for i in which:
                    endings[i] = s
        return endings

    def paired(self, start, drift):
        shape = (len(OPPONENTS), len(BONUSES), len(ARMS), R, len(FIELDS))
        totals = np.zeros(shape, dtype="<i2")
        for seat in (0, 1):
            # A player with no initial quad can never diverge from the reference.
            if not old.quad(start.hands[seat]):
                continue
            for j, opp in enumerate(OPPONENTS):
                ends = self.games(start, seat, opp, drift)
                for k, b in enumerate(BONUSES):
                    base = k * STRIDE
                    ref = ends[base]
                    start_values = components(ref, seat, b)
                    table = totals[j, k].reshape(-1, len(FIELDS))
                    for r, s in enumerate(ends[base + 1:base + STRIDE]):
                        if s is ref:
                            continue
                        left, extra, bombs, win = components(s, seat, b) - start_values
                        table[r] += (left + extra + bombs, win, left, extra, bombs, s.history != ref.history)
        return totals


@lru_cache(maxsize=1)
def arena():
    return Arena()


def empty_drift():
    return np.zeros((len(BONUSES), 1 + len(RL) * R))


def chunk(spec):
    first, count = spec
    drift = empty_drift()
    seeds, rows = [], []
    for seed in range(first, first + count):
        start = deal(seed)
        if not any(map(old.quad, start.hands)):
            continue
        totals = arena().paired(start, drift)
        if totals.any():
            seeds.append(seed)
            rows.append(totals)
    shape = (len(rows), len(OPPONENTS), len(BONUSES), len(ARMS), R, len(FIELDS))
    return np.asarray(seeds, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape), drift
