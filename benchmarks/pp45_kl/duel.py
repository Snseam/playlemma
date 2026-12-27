"""Independent direct KL-vs-free replication, after the first two-opponent study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from benchmarks.pp45_adapt.breakdown import components
from benchmarks.pp45_adapt.train import quad
from benchmarks.pp45_adapt.trial import bootstrap, interval
from research.pp45.adapt import situation
from research.pp45.anchored import WIDTH, encoding
from research.pp45.rule_player import _routes
from research.pp45.transfer import candidates
from pp45.engine import deal
from pp45.player import View
from .train import BONUSES, HERE, WINDOW, digest, load, save, train_one
from .trial import HOLDOUTS, LOCK, REPORT, protocol

SEEDS = tuple(947000001 + 1000000 * i for i in range(6))
FIRST, COUNT = 954000001, 1048576
BETAS = (2, 0)
PAIRS = ("anchored_vs_free", "anchored_vs_reference", "free_vs_reference")
SPEC = HERE / "duel_protocol.json"
WEIGHTS = HERE / "duel_policies.json"
RESULT = HERE / "duel_results.json"
R = len(SEEDS)
SHAPE = (len(BONUSES), len(PAIRS), R, 2)


def plan():
    previous = protocol()
    if previous != json.loads(LOCK.read_bytes()) or previous["chosen"] != "beta-2":
        raise ValueError("Unexpected prior selection")
    if json.loads(REPORT.read_bytes())["protocol"] != digest(LOCK):
        raise ValueError("Main result changed")
    blocks = [*HOLDOUTS, *((s, WINDOW) for s in SEEDS), (FIRST, COUNT)]
    if any(a + n > b for (a, n), (b, _) in zip(blocks, blocks[1:])):
        raise ValueError("Overlapping seeds")
    return dict(main=digest(REPORT), algorithm=digest(HERE / "duel.py"),
                first=FIRST, deals=COUNT, bonuses=list(BONUSES), training_seeds=list(SEEDS),
                penalties=list(BETAS), comparisons=list(PAIRS),
                primary="Only beta=2 vs beta=0 head-to-head, matched fresh training, greedy both seats. "
                        "Mean per deal across two seats, four bonuses and six training repeats. "
                        "95% percentile interval with 10000 whole-deal bootstrap draws, lower bound > 0.",
                descriptive="Each arm vs original, components, bonuses, individual training runs and wins. "
                            "Separate replication. Do not pool with main.")


def tasks():
    return [(b, s, k) for s in SEEDS for b in BONUSES for k in BETAS]


def read_runs():
    saved = json.loads(WEIGHTS.read_bytes())
    if saved["protocol"] != digest(SPEC):
        raise ValueError("Duel training protocol changed")
    runs = saved["runs"]
    if [(r["bonus"], r["first"], r["beta"]) for r in runs] != tasks():
        raise ValueError("Wrong training set")
    return runs


def retrain(pool, check):
    if not check and WEIGHTS.exists():
        raise FileExistsError(WEIGHTS)
    start = perf_counter()
    runs = list(pool.map(train_one, tasks()))
    if check:
        for expected, actual in zip(read_runs(), runs, strict=True):
            np.testing.assert_allclose(expected["weights"], actual["weights"], rtol=1e-8, atol=1e-8)
            for a, b in zip(expected["batches"], actual["batches"], strict=True):
                if any(a[k] != b[k] for k in a if k not in ("collect_s", "update_s")):
                    raise ValueError("Duel training changed")
    else:
        save(WEIGHTS, dict(protocol=digest(SPEC), runs=runs))
    print("Duel policies", len(runs), round(perf_counter() - start, 2), "s")


class Matches:
    def __init__(self):
        model = load()["hyper"]
        self.heads = [model.bind(b) for b in BONUSES]
        by_key = {(r["bonus"], r["first"], r["beta"]): r["weights"] for r in read_runs()}
        self.weights = np.array([[by_key[b, s, k] for k in BETAS for s in SEEDS] +
                                 [np.zeros(WIDTH)] for b in BONUSES])
        # Map (seat, bonus, matchup, replicate, seat of left policy) to a score row.
        b, pair, repeat, left = np.indices(SHAPE)
        indices = np.empty((2, *SHAPE), dtype=int)
        for seat in (0, 1):
            on_left = left == seat
            free = (on_left & (pair == 2)) | (~on_left & (pair == 0))
            ref = ~on_left & (pair != 0)
            indices[seat] = (2 * R + 1) * b + np.where(ref, 2 * R, repeat + R * free)
        self.rows = indices.reshape(2, -1)
        self.bonus = b.ravel()
        self.all = np.arange(len(self.bonus))

    def games(self, initial):
        pending = [(initial, self.all)]
        while pending:
            state, which = pending.pop()
            while state.winner is None:
                v = View.from_state(state)
                if situation(v):
                    table = _routes(v)
                    picks = np.asarray([table.evaluate(b)[0] for b in BONUSES])[self.bonus[which]]
                else:
                    ids = candidates(v)
                    if len(ids) == 1:
                        state = state.play(v.actions[ids[0]])
                        continue
                    # All four rules have identical hidden features. Only the reference
                    # output weights and learned corrections differ.
                    first, phi = encoding(v, self.heads[0], ids)
                    logits = np.zeros((len(BONUSES), len(ids)))
                    logits[0] = first
                    for i, h in enumerate(self.heads[1:], 1):
                        logits[i] = 10 * (phi[:, :32] @ h.output)
                    values = logits[:, None, :] + self.weights @ phi.T
                    positions = values.argmax(axis=-1).ravel()[self.rows[v.seat, which]]
                    picks = np.asarray(ids)[positions]
                if np.all(picks == picks[0]):
                    state = state.play(v.actions[picks[0]])
                    continue
                for i in np.unique(picks):
                    pending.append((state.play(v.actions[i]), which[picks == i]))
                break
            else:
                yield which, state

    def paired(self, start):
        # With no initial quad both sides play identically for all three matchups.
        if not any(map(quad, start.hands)):
            return None
        states = list(self.games(start))
        if len(states) == 1:
            return None
        table = np.empty((len(self.all), 4), dtype="<i2")
        for which, end in states:
            raw, extra, _, win = components(end, 0, 1)
            table[which] = (raw, extra, end.bombs[0] - end.bombs[1], win)
        # Subtract seat-zero scores in the swapped game. For wins the difference
        # equals (two left-side wins - 1), so its mean/2 is the excess over 50%.
        left, right = np.moveaxis(table.reshape(*SHAPE, 4), -2, 0)
        diff = left - right
        diff[..., 2] *= np.asarray(BONUSES, dtype="<i2")[:, None, None]
        return diff if diff.any() else None


@lru_cache(maxsize=1)
def matches():
    return Matches()


def chunk(first):
    seeds, data = [], []
    for seed in range(first, first + 2048):
        result = matches().paired(deal(seed))
        if result is not None:
            seeds.append(seed)
            data.append(result)
    return np.asarray(seeds, dtype="<i4"), np.asarray(data, dtype="<i2").reshape(len(seeds), *SHAPE[:-1], 4)


def summarize(rows):
    scale = 2 * len(BONUSES) * R
    net = rows[..., :3].sum(axis=-1)
    main = bootstrap(net[:, :, 0].sum(axis=(1, 2)), COUNT, scale)
    summaries = {}
    for j, name in enumerate(PAIRS):
        values = net[:, :, j]
        totals = rows[:, :, j].sum(axis=(1, 2)) / scale
        summaries[name] = dict(
            net=interval(values.sum(axis=(1, 2)) / scale, COUNT), win_delta=interval(totals[:, 3], COUNT),
            components={k: round(float(totals[:, i].sum() / COUNT), 8)
                        for i, k in enumerate(("remaining", "shutout", "bombs"))},
            by_bonus={str(b): interval(values[:, i].mean(axis=1) / 2, COUNT) for i, b in enumerate(BONUSES)},
            by_seed={str(s): interval(values[:, :, i].mean(axis=1) / 2, COUNT) for i, s in enumerate(SEEDS)})
    return dict(primary=main, passed=main["low"] > 0, comparisons=summaries)


def run(mode, jobs):
    config = plan()
    if mode == "freeze":
        save(SPEC, config)
        print("Duel protocol", digest(SPEC))
        return
    if config != json.loads(SPEC.read_bytes()):
        raise ValueError("Duel protocol changed")
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if mode in ("train", "check"):
            retrain(pool, mode == "check")
            if mode == "train":
                return
        read_runs()
        if COUNT % 2048:
            raise ValueError("Partial final chunk")
        rows, indices = [], []
        for i, (keys, batch) in enumerate(pool.map(chunk, range(FIRST, FIRST + COUNT, 2048)), 1):
            if i % 128 == 0:
                print("Duel deals", i * 2048)
            indices.append(keys)
            rows.append(batch)
    keys, data = np.concatenate(indices), np.concatenate(rows)
    if not np.all(np.diff(keys) > 0):
        raise ValueError("Wrong deal order")
    trace = sha256(keys.astype("<i4").tobytes())
    trace.update(data.astype("<i2").tobytes())
    result = dict(protocol=digest(SPEC), weights=digest(WEIGHTS), paired_sha256=trace.hexdigest(),
                  deals=COUNT, stored=len(data), **summarize(data))
    if mode == "test":
        save(RESULT, result)
    elif result != json.loads(RESULT.read_bytes()):
        raise ValueError("Fresh duel replay differs")
    print(mode, result["primary"], result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "train", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
