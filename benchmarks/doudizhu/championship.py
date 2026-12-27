"""Bounded, paired V7 tournament against pinned public weights, with a replayable action log."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/doudizhu/cache/runtime"), str(ROOT)]

from benchmarks.doudizhu import fpdou, perfect, residual, v7, v7_lock
from projects.doudizhu.rules import TRUMPS, deal, settle

def available(v, opponent):
    if opponent != "PerfectDou":
        return v, range(len(v.actions))
    keep = tuple(i for i, m in enumerate(v.actions) if perfect.supported(m.cards))
    if len(keep) == len(v.actions):
        return v, keep
    if not keep:
        raise ValueError("empty shared action space")
    return replace(v, actions=tuple(v.actions[i] for i in keep)), keep


@lru_cache(maxsize=1)
def codec():
    import atexit
    c = perfect.Codec()
    atexit.register(c.close)
    return c


def rival(v, name):
    if len(v.actions) == 1:
        return 0
    if name == "ResNet":
        return int(residual.forward(*residual.observation(v, range(len(v.actions)))).argmax())
    if name == "PerfectDou":
        return codec().choose(v)
    if name.startswith("FPDou-"):
        return fpdou.choose(v, name.split("-")[1])
    raise ValueError("unknown opponent")


def match(seed, opponent, side):
    g = deal(seed)
    while g.landlord is None:
        g = g.step(int(g.turn == seed % 3))
    policies = [v7.Policy() for _ in range(3)]
    trace, times, turns = [], [0, 0], [0, 0]
    excluded, overrides = [0, 0], Counter()
    while g.turn is not None:
        full = g.actor()
        v, keep = available(full, opponent)
        team = int(v.seat != v.landlord)
        excluded[team] += len(full.actions) - len(keep)
        start = perf_counter_ns()
        if side == team:
            policy = policies[v.seat]
            j = policy.choose(v, v is not full)
            if policy.actor.overridden:
                overrides[policy.reason] += 1
        else:
            j = rival(v, opponent)
        i = keep[j]
        times[team] += perf_counter_ns() - start
        turns[team] += 1
        g = g.step(i)
        trace.append(i)
    return dict(landlord=g.landlord, actions=trace, scores=settle(g)["scores"],
                excluded=excluded, overrides=overrides,
                bombs=sum(m.kind in TRUMPS for _, m in g.history), turns=turns, time_ns=times)


def duplicate(key):
    seed, name = key
    return dict(seed=seed, rival=name, pair=[match(seed, name, side) for side in range(2)])


def run(start, n, output, workers):
    v7_lock.verify(Path(__file__))
    tasks = [(seed, name) for seed in range(start, start + n) for name in v7_lock.rivals(seed)]
    with ProcessPoolExecutor(workers) as pool, (output / "games.jsonl").open("x") as f:
        for i, row in enumerate(pool.map(duplicate, tasks)):
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            if (i + 1) % 32 == 0:
                print("pairs", i+1, flush=True)
    print("done", len(tasks), flush=True)


if __name__ == "__main__":
    _, _, _, start, n, directory, _, workers = sys.argv
    run(int(start), int(n), Path(directory), int(workers))
