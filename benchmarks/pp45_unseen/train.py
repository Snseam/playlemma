"""Fit source-only event coefficients, then fresh specialists and bounded KL updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from time import perf_counter, process_time

import numpy as np

from benchmarks.pp45_adapt.calibrate import correction, design
from benchmarks.pp45_adapt.train import NAMES, OPT
from benchmarks.pp45_kl.train import RATE, STEPS, load
from research.pp45.adapt import episode, initial, update
from research.pp45.anchored import WIDTH, improve
from research.pp45.transfer import Adapter
from research.pp45.unseen import collect, event_scores, offset
from pp45.engine import deal
from .design import (BATCH, EVENT, HERE, RIDGE, RL, RULES, SCRATCH, SEEDS, SOURCE, SPEC,
                     SPLIT, digest, save, seeds, verify)

AUX = HERE / "event.json"
FILE = HERE / "policies.json"


def times(start, cpu):
    return dict(seconds=round(perf_counter()-start, 6), cpu=round(process_time()-cpu, 6))


def event_chunk(keys):
    head = initial(load(), "tuned", SOURCE.bomb, 0)
    blocks = [block for key in keys for block in episode(deal(key), 10, head, event_scores)]
    return design(head, np.vstack([x for x, _ in blocks]))[0], np.concatenate([y for _, y in blocks])


def fit_source(pool):
    start = perf_counter()
    keys = list(seeds(EVENT[0]))
    if len(keys) != EVENT[1]:
        raise ValueError("Missing source deals")
    chunks = [keys[i:i+BATCH] for i in range(0, len(keys), BATCH)]
    x, y = (np.concatenate(a) for a in zip(*pool.map(event_chunk, chunks)))
    w = correction(x, y, RIDGE)
    return dict(protocol=digest(SPEC), partition=digest(SPLIT), labels=len(y), nonzero=int((y != 0).sum()),
                data=sha256(np.column_stack((x, y)).astype("<f8").tobytes()).hexdigest(),
                weights=w.tolist(), seconds=round(perf_counter()-start, 6))


def event():
    data = json.loads(AUX.read_bytes())
    if data["protocol"] != digest(SPEC) or data["partition"] != digest(SPLIT):
        raise ValueError("Mismatched source model")
    return np.asarray(data["weights"])


def scratch(rule, first):
    start, cpu = perf_counter(), process_time()
    head = initial(load(), "scratch", rule.bomb, first)
    stream = seeds(first)
    x, y, snapshots, logs = [], [], {}, []
    trace = sha256()
    n = 0
    for budget in SCRATCH:
        for key in islice(stream, budget-n):
            n += 1
            for a, b in episode(deal(key), rule.bomb, head, rule.scores):
                x.append(a)
                y.append(b)
                trace.update(a.astype("<f8").tobytes())
                trace.update(b.astype("<f8").tobytes())
        if n != budget:
            raise ValueError("Short specialist stream")
        head, _ = update(head, np.vstack(x), np.concatenate(y), first+n, **OPT)
        snapshots["scratch"+str(n)] = {k: getattr(head, k).tolist() for k in NAMES}
        logs.append(dict(n=n, extra=sum(map(len, y)), data=trace.hexdigest(), **times(start, cpu)))
    return snapshots, logs


def rl(rule, first, beta, limit):
    start, cpu = perf_counter(), process_time()
    head = load()["hyper"].bind(rule.bomb)
    shift = offset(rule, event())
    w = np.zeros(WIDTH)
    stream = seeds(first)
    trace = sha256()
    snapshots, logs = {}, []
    extra = 0
    for n in range(BATCH, limit+1, BATCH):
        keys = list(islice(stream, BATCH))
        if len(keys) != BATCH:
            raise ValueError("Short policy stream")
        batch, branches = collect(((k, deal(k)) for k in keys), rule, head, shift, w)
        extra += branches
        for a in batch:
            trace.update(a.astype("<f8").tobytes())
        w = improve(w, batch, beta, rate=RATE / np.sqrt(n // BATCH), steps=STEPS)
        if n in RL:
            snapshots[("kl" if beta else "free")+str(n)] = (shift+w).tolist()
            logs.append(dict(n=n, extra=extra, data=trace.hexdigest(), **times(start, cpu)))
    return snapshots, logs


def fit(task):
    rule, first, kind = task
    if kind == "scratch":
        snapshots, logs = scratch(rule, first)
    else:
        snapshots, logs = rl(rule, first, 2 if kind == "kl" else 0, RL[-1] if kind == "kl" else RL[1])
    return dict(rule=rule.key, first=first, kind=kind, weights=snapshots, logs=logs)


def tasks():
    return [(r, s, m) for s in SEEDS for r in RULES for m in ("scratch", "kl", "free")]


def policy_data():
    verify()
    data = json.loads(FILE.read_bytes())
    if (data["event"] != digest(AUX) or data["partition"] != digest(SPLIT)
            or [(g["rule"], g["first"], g["kind"]) for g in data["runs"]]
            != [(r.key, s, m) for r, s, m in tasks()]):
        raise ValueError("Unmatched rule-specific fits")
    return data


def heads():
    return {(g["rule"], g["first"], name): (Adapter(*(np.asarray(w[k]) for k in NAMES))
            if name.startswith("scratch") else np.asarray(w))
            for g in policy_data()["runs"] for name, w in g["weights"].items()}


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in ("seconds", "cpu", "jobs")}
    if isinstance(value, list):
        return list(map(stable, value))
    return value


def run(check, jobs):
    verify()
    if not check and (FILE.exists() or AUX.exists()):
        raise FileExistsError("Use check to replay")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        aux = fit_source(pool)
        if not check:
            save(AUX, aux)
        elif stable(aux) != stable(json.loads(AUX.read_bytes())):
            raise ValueError("Source event fit changed")
        print("Source model", aux["labels"], aux["nonzero"], aux["seconds"], flush=True)
        runs = []
        for row in pool.map(fit, tasks()):
            runs.append(row)
            if len(runs) % 12 == 0:
                print(len(runs), "fits", round(perf_counter()-start, 1), "s", flush=True)
    data = dict(partition=digest(SPLIT), event=digest(AUX), jobs=jobs,
                seconds=round(perf_counter()-start, 3), runs=runs)
    if not check:
        save(FILE, data)
    elif stable(data) != stable(policy_data()):
        raise ValueError("Trained weights or rollouts changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
