"""Repeat a frozen training recipe with fresh data. This audit has no release authority."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from . import ROOT, cycle, history, league, policies, store, train
from .store import digest, read, seal


def _metric(rows, key, opponents):
    return np.array([[(g["seat"] == g["winner"], g["score"])
                      for op in opponents for g in r["games"][key][op]] for r in rows], float).mean(axis=1)


def interval(data, draws=4000, seed=170320):
    """Crossed bootstrap. Reuse the same resampled deals across all retrainings."""
    n, m, d = data.shape
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, d))
    for i in range(0, draws, 100):
        out = samples[i:i+100]
        runs = rng.multinomial(n, np.full(n, 1/n), len(out))/n
        deals = rng.multinomial(m, np.full(m, 1/m), len(out))/m
        out[:] = np.einsum("br,bm,rmd->bd", runs, deals, data, optimize=True)
    return {key:dict(mean=float(column.mean()), ci95=np.quantile(samples[:,j], [.025,.975]).tolist(),
                     groups=column.mean(axis=1).tolist())
            for j, (key, column) in enumerate(zip(("delta_win","delta_net"), data.transpose(2,0,1)))}


def summarize(rows, trial, runs):
    keys = list(dict.fromkeys([trial["control"], trial["candidate"], *[v[k] for v in runs for k in ("model","free")]]))
    values = {k:_metric(rows, k, trial["opponents"]) for k in keys}
    arms = {k:np.stack([values[v[k]] for v in runs]) for k in ("free","model")}
    base = values[trial["control"]]
    return dict(free=interval(arms["free"]-base), model=interval(arms["model"]-base),
                free_minus_model=interval(arms["free"]-arms["model"]),
                snapshot=interval((values[trial["candidate"]]-base)[None, :, :]))


def run(home, number, groups, deals, jobs, seconds):
    if not (1 <= number and 2 <= groups <= 20 and deals > 0 and 1 <= jobs <= 32 and 0 < seconds <= 86400):
        raise ValueError("invalid replication budget")
    deadline = monotonic()+seconds
    with store.coordinator(home):
        league.check_stop(home, deadline)
        folder = home/"rounds"/f"{number:06d}"
        ref, report = read(folder/"plan.json"), read(folder/"report.json")
        if read(folder/"done.json")["report"] != digest(report) or ref["external"]:
            raise ValueError("requires a sealed, internal-only training round")
        if ref["protocol"]["engine"] != policies.engine_id():
            raise ValueError("different policy engine")
        policies.prepare()
        if history.prepare(home) != read(home/"history.json"):
            raise ValueError("historical index changed")
        trial = dict(source=digest(report), recipe=ref["recipe"], parent=ref["parent"],
                     control=ref["control"], candidate=report["selected"]["key"],
                     train=ref["counts"]["train"], groups=groups, deals=deals, opponents=ref["opponents"],
                     protocol=cycle.protocol(), code=sha256(Path(__file__).read_bytes()).hexdigest(),
                     arms=["model","free"], seed=170320, draws=4000)
        tag = f"replicate-{number}"
        out = home/tag
        seal(out/"plan.json", trial)
        versions, counts = [], []
        with ProcessPoolExecutor(jobs) as pool:
            for i in range(groups):
                seeds = cycle.fresh(home, f"{tag}:train:{i}", trial["train"])
                data, info = train.selfplay(pool, home, out/f"train{i}", seeds, trial["control"],
                                            trial["parent"], cycle.LIMITS, deadline)
                fit = train.train(home, data, [], trial["parent"], trial["recipe"])
                seal(out/f"fit{i}.json", dict(fit=fit, info=info))
                versions.append({k:fit["versions"][k] for k in trial["arms"]})
                counts.append(info)
                print(f"refit {i+1}/{groups}", flush=True)
            keys = [trial["control"], trial["candidate"], *[k for v in versions for k in v.values()]]
            if len(set(keys)) != len(keys):
                raise ValueError("identical seeds or weights, cannot count independent snapshots")
            seal(out/"freeze.json", dict(trial=digest(trial), versions=versions, training=counts))
            seeds = cycle.fresh(home, f"{tag}:holdout", deals)
            rows, summary = league.matches(pool, home, out/"test", seeds, "dev", keys, trial["opponents"],
                                          cycle.LIMITS, deadline)
        result = dict(plan=digest(trial), versions=versions, training=counts, matches=summary,
                      scores=summarize(rows, trial, versions))
        seal(out/"result.json", result)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=ROOT/"evolution/cache/field")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--groups", type=int, default=6)
    p.add_argument("--deals", type=int, default=1024)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seconds", type=int, default=3600)
    a = p.parse_args()
    print(json.dumps(run(a.home.resolve(), a.round, a.groups, a.deals, a.jobs, a.seconds)["scores"], indent=2))
