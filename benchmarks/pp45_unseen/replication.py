"""New deal replication of the predeclared gates only. No pooling, no refits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np

from . import arena, trial
from .design import (FAST, HERE, PAIRS, PLAN, REFERENCES, RULES, SEEDS, allocate, deal,
                     digest, hands, read, save, seeds)

SPEC = HERE / "replication_protocol.json"
OUT = HERE / "replication_results.json"
SPAN = (1224000001, 262144)
MATCHES = [(a, b) for a in FAST for b in REFERENCES]


def plan():
    trial.verify()
    main = json.loads(trial.RESULT.read_bytes())
    if main["lock"] != digest(trial.LOCK) or main["archive"] != digest(trial.ROWS):
        raise ValueError("Main experiment changed")
    seen = {hands(deal(k)) for x in PLAN.values() for k in range(x["first"], x["first"]+x["deals"])}
    for start in read():
        seen.update(hands(deal(k)) for k in seeds(int(start)))
    return dict(main=digest(trial.RESULT), code=digest(HERE / "replication.py"),
                matches=[list(p) for p in MATCHES], split=allocate(seen, *SPAN),
                aim="A marginal KL1024 versus KL4096 lower bound in the main test motivates "
                    "a new natural-deal replication. Keep all three gates and both references, "
                    "same thresholds and resampling. Also record consistency of the zero-shot "
                    "pattern and KL1024 vs KL4096 on all four rules. Same eight trained groups. "
                    "Descriptive confirmation only. No change to the primary verdict.")


def play(keys):
    ids, values = arena.play(keys)
    rows = values[:, :, [PAIRS.index(p) for p in MATCHES]]
    nz = rows.any(axis=(1, 2, 3, 4))
    return ids[nz], rows[nz]


def run(check, jobs):
    spec = plan()
    if check:
        if json.loads(SPEC.read_bytes()) != spec:
            raise ValueError("New partition changed")
    else:
        save(SPEC, spec)
    start = perf_counter()
    split = spec["split"]
    exclude = set(split["exclude"])
    keys = [k for k in range(split["first"], split["stop"]) if k not in exclude]
    if len(keys) != SPAN[1]:
        raise ValueError("Bad replication size")
    print("Frozen", digest(SPEC), "excluded", len(exclude), flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        chunks = [keys[k:k+1024] for k in range(0, len(keys), 1024)]
        ids, rows = (np.concatenate(t) for t in zip(*pool.map(play, chunks)))
        if not np.all(np.diff(ids) > 0) or not np.isin(ids, keys).all():
            raise ValueError("Unexpected replication deals")
        tasks = ((r, p, rows[:, j, k], len(keys)) for j, r in enumerate(RULES) for k, p in enumerate(MATCHES))
        results = {r.key: {} for r in RULES}
        for key, match, data in pool.map(trial.compare, tasks):
            results[key][match] = data
    data = dict(protocol=digest(SPEC), trace=trial.trace(ids, rows), deals=len(keys),
                seeds=list(SEEDS), passed=trial.gates(results), results=results)
    if check:
        if data != json.loads(OUT.read_bytes()):
            raise ValueError("Replication outcomes changed")
    else:
        save(OUT, data)
    print("Replication", data["passed"], round(perf_counter()-start, 1), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
