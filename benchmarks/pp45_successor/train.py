"""Fit a source-only successor network and matched on-policy corrections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from time import perf_counter, process_time

import numpy as np

from benchmarks.pp45_unseen import train as old
from research.pp45.anchored import WIDTH, improve, pack, rollouts
from research.pp45.unseen import offset
from .design import (AUDIT, BATCH, BUDGETS, FRESH, HERE, MODES, PART, RULES, SEEDS,
                     SOURCE, SPEC, deal, digest, keys, prev, save, sf, verify)

NETWORK = HERE / "network.json"
FILE = HERE / "policies.json"


@lru_cache(maxsize=1)
def source():
    return old.load()["hyper"], old.event()


def examples(ids):
    head = source()[0].bind(SOURCE.bomb)
    samples = [p for key in ids for p in sf.examples(deal(key), head)]
    x, y = (np.vstack(col) for col in zip(*samples))
    first = np.zeros(len(y), dtype=bool)
    first[np.cumsum([0]+[len(a) for a, _ in samples[:-1]])] = True
    return x, y, first, sf.representation(x[~first], head)


def build(pool, ids):
    chunks = [ids[i:i+BATCH] for i in range(0, len(ids), BATCH)]
    x, y, first, phi = (np.concatenate(c) for c in zip(*pool.map(examples, chunks)))
    trace = sha256(np.column_stack((x, y, first)).astype("<f8").tobytes()).hexdigest()
    return x, y, first, trace, phi


def fit_source(pool):
    start = perf_counter()
    x, y, first, trace, phi = build(pool, list(prev.seeds(prev.EVENT[0])))
    # Check exact agreement with the previous experiment's signed event labels.
    prior = sha256(np.column_stack((phi, y[~first, 2])).astype("<f8").tobytes()).hexdigest()
    if prior != json.loads(old.AUX.read_bytes())["data"]:
        raise ValueError("Source trajectories changed")
    params = sf.fit(x, y, **sf.CONFIG)
    duration = perf_counter()-start
    a, b, ref, audit_trace, _ = build(pool, keys(AUDIT[0]))
    pred = sf.predict(a, params)
    actual, estimated = b[~ref, :3], pred[~ref, :3]
    rate = float(y[:, 3].mean())
    audit = dict(trace=audit_trace, rows=len(a), alternatives=len(actual),
                 rmse=np.sqrt(((estimated-actual)**2).mean(axis=0)).tolist(),
                 zero_rmse=np.sqrt((actual**2).mean(axis=0)).tolist(),
                 brier=float(((pred[:, 3]-b[:, 3])**2).mean()),
                 constant_brier=float(((rate-b[:, 3])**2).mean()))
    return dict(protocol=digest(SPEC), partition=digest(PART), source_trace=trace,
                rows=len(y), decisions=int(first.sum()), previous_trace=prior,
                seconds=round(duration, 4), audit=audit, weights=[p.tolist() for p in params])


@lru_cache(maxsize=1)
def network():
    data = json.loads(NETWORK.read_bytes())
    if data["protocol"] != digest(SPEC) or data["partition"] != digest(PART):
        raise ValueError("Mismatched source network")
    return tuple(np.asarray(x) for x in data["weights"])


def actor(rule, w, focus=False, mix=sf.MIX):
    model, event = source()
    return sf.Actor(rule, network(), model.bind(rule.bomb), model.bind(10),
                    offset(rule, event), w, focus, mix)


def adapt(task):
    rule, seed, mode = task
    if mode in ("scratch", "kl"):
        return old.fit(task)
    start, cpu = perf_counter(), process_time()
    w = np.zeros(WIDTH)
    stream = prev.seeds(seed)
    logs, weights = [], {}
    trace = sha256()
    decisions = branches = 0
    for i in range(1, BUDGETS[-1]//BATCH+1):
        full = actor(rule, w)
        focused = actor(rule, w, True)
        samples = []
        ids = list(islice(stream, BATCH))
        if len(ids) != BATCH:
            raise ValueError("Short training stream")
        for j, key in enumerate(ids, start=1+(i-1)*BATCH):
            player = full if mode == "all" or j % 5 == 0 else focused
            samples.extend(rollouts(deal(key), player, key*1000003+7463, rule.scores))
        batch = pack(samples)
        for matrix in batch:
            trace.update(matrix.astype("<f8").tobytes())
        decisions += len(samples)
        branches += sum(len(x[0])-1 for x in samples)
        w = improve(w, batch, 0 if mode == "free" else 2, rate=old.RATE/np.sqrt(i), steps=old.STEPS)
        if i*BATCH in BUDGETS:
            weights[mode+str(i*BATCH)] = w.tolist()
            logs.append(dict(n=i*BATCH, decisions=decisions, extra=branches, data=trace.hexdigest(),
                             **old.times(start, cpu)))
    return dict(rule=rule.key, first=seed, kind=mode, weights=weights, logs=logs)


def tasks():
    return [(r, s, m) for s in SEEDS for r in FRESH for m in ("scratch", "kl")] + [
            (r, s, m) for s in SEEDS for r in RULES for m in MODES]


def load():
    verify()
    data = json.loads(FILE.read_bytes())
    if data["network"] != digest(NETWORK) or [(g["rule"], g["first"], g["kind"])
            for g in data["runs"]] != [(r.key, s, m) for r, s, m in tasks()]:
        raise ValueError("Incorrect trial weights")
    return data


def heads():
    bank = old.heads()
    for row in load()["runs"]:
        for name, value in row["weights"].items():
            if name.startswith("scratch"):
                value = old.Adapter(*(np.asarray(value[k]) for k in old.NAMES))
            else:
                value = np.asarray(value)
            key = row["rule"], row["first"], ("sf"+name if name.startswith("free") else name)
            if key in bank:
                raise ValueError("Duplicate key")
            bank[key] = value
    return bank


def run(mode, jobs):
    verify()
    if mode == "train" and (FILE.exists() or NETWORK.exists()):
        raise FileExistsError("Use check to replay")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        data = fit_source(pool)
        if mode == "train":
            save(NETWORK, data)
        elif old.stable(data) != old.stable(json.loads(NETWORK.read_bytes())):
            raise ValueError("Source model changed")
        print("Source fit", data["seconds"], data["audit"], flush=True)
        runs = []
        for row in pool.map(adapt, tasks()):
            runs.append(row)
            if len(runs) % 16 == 0:
                print(len(runs), "of", len(tasks()), round(perf_counter()-start, 1), "s", flush=True)
    data = dict(network=digest(NETWORK), runs=runs, jobs=jobs, seconds=round(perf_counter()-start, 2))
    if mode == "train":
        save(FILE, data)
    elif old.stable(data) != old.stable(load()):
        raise ValueError("Training failed to reproduce")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.mode, args.jobs)
