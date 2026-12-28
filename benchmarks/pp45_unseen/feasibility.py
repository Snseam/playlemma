"""Exploratory direct duel. Suppress only impossible shutout corrections, no refit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from benchmarks.pp45_adapt.calibrate import design
from research.pp45.adapt import inputs
from research.pp45.unseen import offset
from . import arena, replication, train, trial
from .design import HERE, RULES, allocate, deal, digest, hands, read, save, seeds

SPEC = HERE / "feasibility_protocol.json"
OUT = HERE / "feasibility_results.json"
SPAN = (1226000001, 131072)
CHANGED = RULES[1:]


def plan():
    trial.verify()
    previous = json.loads(replication.SPEC.read_bytes())
    if (previous["main"] != digest(trial.RESULT)
            or json.loads(replication.OUT.read_bytes())["protocol"] != digest(replication.SPEC)):
        raise ValueError("Changed replication protocol")
    seen = {hands(deal(k)) for x in replication.PLAN.values()
            for k in range(x["first"], x["first"]+x["deals"])}
    for start in read():
        seen.update(hands(deal(k)) for k in seeds(int(start)))
    split = previous["split"]
    rejected = set(split["exclude"])
    seen.update(hands(deal(k)) for k in range(split["first"], split["stop"]) if k not in rejected)
    return dict(replication=digest(replication.OUT), code=digest(HERE / "feasibility.py"),
                split=allocate(seen, *SPAN), rules=[r.key for r in CHANGED],
                aim="Post-main diagnostic. Zero-shot vs identical zero-shot with the shutout "
                    "offset disabled whenever both players have already shed cards. Masked "
                    "side scored first. Three two-sided 98.333% paired intervals on net. "
                    "Do not change primary gate, weights, or rules. No winner selection.")


def possible(view):
    return len(view.hand) == 15 or view.opp_n == 15


class Diagnostic(arena.Arena):
    def __init__(self):
        model = train.load()["hyper"]
        self.heads = [model.bind(r.bomb) for r in CHANGED]
        self.weights = np.stack([offset(r, train.event()) for r in CHANGED])
        self.rows = np.stack((np.arange(6), np.arange(6) ^ 1))
        self.all = np.arange(6)
        self.ending = np.repeat([int(r.bomb == 10) for r in CHANGED], 2)

    def ranking(self, v, ids):
        x = inputs(v, ids, True)
        phi, _ = design(self.heads[0], x)
        raw = np.stack([h.gains(x[:, :33]) for h in self.heads])
        shifted = raw + self.weights @ phi.T
        values = np.stack((shifted if possible(v) else raw, shifted), axis=1)
        return np.asarray(ids)[np.pad(values, ((0,0), (0,0), (1,0))).argmax(axis=-1).ravel()]

    def paired(self, s):
        if not any(map(arena.quad, s.hands)):
            return None
        ends = [None]*6
        for indices, end in self.games(s):
            for i in indices:
                ends[i] = end
        delta = np.zeros((3, 3), dtype="<i2")
        for j, r in enumerate(CHANGED):
            a, b = ends[2*j:2*j+2]
            if a is b:
                continue
            delta[j] = (r.scores(a, r.bomb)[0] - r.scores(b, r.bomb)[0],
                        b.winner-a.winner, a.history != b.history)
        return delta if delta.any() else None


def play(keys):
    engine = Diagnostic()
    return [(k, x) for k in keys if (x := engine.paired(deal(k))) is not None]


def run(check, jobs):
    spec = plan()
    if check:
        if spec != json.loads(SPEC.read_bytes()):
            raise ValueError("Diagnostic protocol changed")
    else:
        save(SPEC, spec)
    split = spec["split"]
    excluded = set(split["exclude"])
    keys = [k for k in range(split["first"], split["stop"]) if k not in excluded]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [keys[i:i+2048] for i in range(0, len(keys), 2048)]
        records = [v for batch in pool.map(play, batches) for v in batch]
    ids, rows = (np.asarray(x) for x in zip(*records))
    results = {}
    for j, r in enumerate(CHANGED):
        x = rows[:, j]
        # Every player here is fixed. Resample the paired deals only.
        cells, counts = np.unique(x[:, 0], return_counts=True)
        cells, counts = np.append(cells, 0), np.append(counts, len(keys)-len(x))
        draws = np.random.default_rng(trial.RNG).multinomial(len(keys), counts/len(keys), trial.DRAWS)
        alpha = .05/len(CHANGED)
        lo, hi = np.quantile((draws @ cells)/(2*len(keys)), [alpha/2, 1-alpha/2])
        results[r.key] = dict(changed=int(x[:, 2].sum()), mean=float(x[:, 0].sum()/(2*len(keys))), low=float(lo),
                              high=float(hi), win=trial.crossed(x[:, 1:2], len(keys)))
    data = dict(protocol=digest(SPEC), trace=trial.trace(ids, rows), deals=len(keys), results=results)
    if check:
        if data != json.loads(OUT.read_bytes()):
            raise ValueError("Diagnostic changed")
    else:
        save(OUT, data)
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
