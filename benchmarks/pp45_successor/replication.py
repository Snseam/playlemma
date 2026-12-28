"""Replicate with eight new paired adaptation streams and new natural deals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import arena, design, train, trial
from .design import (BATCH, FAST, HERE, PAIRS, PRIMARY, REFERENCES, RULES, SEEDS,
                     allocate, deal, digest, hands, prev, save)
from research.pp45.anchored import WIDTH, improve, pack, rollouts
from research.pp45.unseen import collect, offset

SPEC = HERE/"replication_protocol.json"
FILE = HERE/"replication_policies.json"
LOCK = HERE/"replication_lock.json"
RESULT = HERE/"replication_results.json"
STARTS = [1240000001+i*1000000 for i in range(len(SEEDS))]
SPAN = (1250000001, 262144)
MATCHES = (*PAIRS[:6], PRIMARY, ("focus1024", "all1024"), ("all1024", "old1024"),
           ("all1024", "scratch8192"), ("all1024", "kl4096"), ("focus1024", "mix"))


def ids(part):
    excluded = set(part["exclude"])
    return [k for k in range(part["first"], part["stop"]) if k not in excluded
            and (not part["quad"] or any(map(prev.quad, deal(k).hands)))]


def plan():
    trial.verify()
    saved = json.loads(trial.RESULT.read_bytes())
    if saved["archive"] != digest(trial.ROWS) or saved["lock"] != digest(trial.LOCK):
        raise ValueError("Changed main outcomes")
    seen = {hands(deal(s)) for x in prev.PLAN.values() for s in range(x["first"], x["first"]+x["deals"])}
    for first in prev.read():
        seen.update(hands(deal(k)) for k in prev.seeds(int(first)))
    for p in (design.replication.SPEC, design.feasibility.SPEC):
        seen.update(hands(deal(k)) for k in ids(json.loads(p.read_bytes())["split"]))
    for split in json.loads(design.PART.read_bytes())["splits"]:
        seen.update(hands(deal(k)) for k in ids(split))
    streams = [allocate(seen, s, 1024, True) for s in STARTS]
    return dict(main=digest(trial.RESULT), source=digest(HERE/"replication.py"), streams=streams,
                test=allocate(seen, *SPAN), matches=[list(p) for p in MATCHES],
                scope="New paired focus, all, and previous 1024 corrections. Same source models, "
                      "KL4096 and scratch8192 references frozen at their existing eight weights, "
                      "paired by index. Reapply both main gates separately without pooling.")


def fit(task):
    rule, stream, method = task
    model, event = train.source()
    shift = offset(rule, event)
    w = np.zeros(WIDTH)
    result = {}
    trace = sha256()
    if len(stream) != 1024:
        raise ValueError("Incomplete adaptation stream")
    for start in range(0, len(stream), BATCH):
        chunk = stream[start:start+BATCH]
        if method == "old":
            batch, _ = collect(((k, deal(k)) for k in chunk), rule, model.bind(rule.bomb), shift, w)
        else:
            full, focus = train.actor(rule, w), train.actor(rule, w, True)
            examples = []
            for j, k in enumerate(chunk, start=start+1):
                player = full if method == "all" or j % 5 == 0 else focus
                examples.extend(rollouts(deal(k), player, k*1000003+7463, rule.scores))
            batch = pack(examples)
        for a in batch:
            trace.update(a.astype("<f8").tobytes())
        w = improve(w, batch, 2, rate=train.old.RATE/np.sqrt(start//BATCH+1), steps=train.old.STEPS)
        n = start+BATCH
        if n == 1024 or (method == "focus" and n == 256):
            result[method+str(n)] = (w+shift if method == "old" else w).tolist()
    return dict(rule=rule.key, first=stream[0], data=trace.hexdigest(), weights=result)


def freeze(check, jobs):
    config = plan()
    if check:
        if config != json.loads(SPEC.read_bytes()):
            raise ValueError("Fresh split changed")
    else:
        save(SPEC, config)
    streams = [ids(p) for p in config["streams"]]
    print("Replication plan", digest(SPEC), "test exclusions", len(config["test"]["exclude"]), flush=True)
    tasks = [(r, s, m) for s in streams for r in RULES for m in ("focus", "all", "old")]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = list(pool.map(fit, tasks))
    data = dict(protocol=digest(SPEC), starts=[s[0] for s in streams], runs=runs)
    if not check:
        save(FILE, data)
        save(LOCK, dict(protocol=digest(SPEC), policies=digest(FILE)))
    elif data != json.loads(FILE.read_bytes()):
        raise ValueError("Changed refits")
    print("Replication refits", len(runs), digest(LOCK), flush=True)


@lru_cache(maxsize=1)
def simulator():
    data = json.loads(FILE.read_bytes())
    engine = arena.Arena()
    filled = set()
    for row in data["runs"]:
        j = [r.key for r in RULES].index(row["rule"])
        run = data["starts"].index(row["first"])
        for m, w in row["weights"].items():
            engine.weights[j, arena.NAMES.index(m), run] = w
            filled.add((j, m, run))
    if len(filled) != len(RULES)*4*len(SEEDS):
        raise ValueError("Not all weights were replaced")
    return engine


def play(chunk):
    keep, rows = [], []
    indices = [PAIRS.index(p) for p in MATCHES]
    engine = simulator()
    for k in chunk:
        outcome = engine.paired(deal(k))
        if outcome is not None and outcome[:, indices].any():
            keep.append(k)
            rows.append(outcome[:, indices])
    return np.asarray(keep), np.asarray(rows, dtype="<i2").reshape(
        len(rows), len(RULES), len(MATCHES), len(SEEDS), len(arena.FIELDS))


def evaluate(check, jobs):
    trial.verify()
    spec = json.loads(SPEC.read_bytes())
    if (spec["source"] != digest(HERE/"replication.py") or spec["main"] != digest(trial.RESULT)
            or json.loads(LOCK.read_bytes()) != dict(protocol=digest(SPEC), policies=digest(FILE))):
        raise ValueError("Replication inputs changed")
    requested = ids(spec["test"])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = [requested[i:i+1024] for i in range(0, len(requested), 1024)]
        keys, rows = (np.concatenate(c) for c in zip(*pool.map(play, batches)))
        if len(requested) != SPAN[1] or not np.isin(keys, requested).all() or not np.all(np.diff(keys)>0):
            raise ValueError("Incorrect replication deals")
        tasks = ((r, p, rows[:, j, k], len(requested)) for j, r in enumerate(RULES)
                 for k, p in enumerate(MATCHES))
        results = {r.key: {} for r in RULES}
        for key, match, item in pool.map(trial.compare, tasks):
            results[key][match] = item
    data = dict(lock=digest(LOCK), trace=trial.trace(keys, rows), deals=len(requested),
                results=results, gates=trial.gates(results))
    if not check:
        save(RESULT, data)
    elif data != json.loads(RESULT.read_bytes()):
        raise ValueError("Replication mismatch")
    print(data["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check", "replay"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    start = perf_counter()
    if args.mode != "replay":
        freeze(args.mode == "check", args.jobs)
    evaluate(args.mode != "test", args.jobs)
    print(args.mode, round(perf_counter()-start, 2), "s")
