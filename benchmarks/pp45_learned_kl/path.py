"""Isolate the update path by holding each learned final target constant from batch one."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np

from . import arena, design, examples, train, trial
from .design import BONUSES, HERE, base, digest, read, save, split

SPAN = (1167000001, 262144)
PAIRS = (("dynamic", "last_dynamic"), ("stage", "last_stage"),
         ("dynamic", "last_stage"), ("last_stage", "rule"), ("last_stage", "fixed"))
MODES = ("dynamic", "stage", "last_dynamic", "last_stage", "rule", "fixed")
SPEC = HERE / "path_protocol.json"
FILE = HERE / "path_policies.json"
LOCK = HERE / "path_lock.json"
RESULT = HERE / "path_results.json"


def plan():
    trial.verify()
    data = read()
    return dict(main=digest(trial.LOCK), source=digest(HERE / "path.py"),
                sessions=data["sessions"], candidates=list(MODES), pairs=[list(p) for p in PAIRS],
                span=list(SPAN), rng=data["rng"], draws=data["draws"],
                design="Exploratory, fresh deals, same 12 training seeds. Refit from zero "
                       "with the realized last target held constant. Last_dynamic uses hindsight "
                       "on training only and is not deployable. Compare each varying schedule "
                       "to its own constant-final control with crossed 97.5% intervals. "
                       "Other comparisons report descriptive 95% intervals. No pooling.")


def exclusions():
    data = read()
    seen = design.history()
    for seed in (*data["teachers"], *data["sessions"]):
        seen.update(split.training(seed))
    for span in (design.SANITY, design.TEACH, design.AUDIT, *design.TEST):
        split.scan(seen, *span)
    return split.scan(seen, *SPAN)


def refit(group):
    b, seed = group["bonus"], group["seed"]
    head = base.load()["hyper"].bind(b)
    targets = {m: group["batches"][m][-1]["target"] for m in ("dynamic", "stage")}
    weights = {}
    for target in sorted(set(targets.values())):
        w = np.zeros(base.WIDTH)
        for _, deals, settings in examples.batches(seed):
            batch, _ = base.collect(deals, b, head, w)
            w = base.target_kl.adjust(w, batch, target=target, **settings).weights
        weights[target] = w.tolist()
    for m in targets:
        if all(row["target"] == targets[m] for row in group["batches"][m]):
            if weights[targets[m]] != group["weights"][m]:
                raise ValueError("Unchanged schedule differs from its constant refit")
    return dict(bonus=b, seed=seed, targets=targets,
                weights={"last_"+m: weights[t] for m, t in targets.items()})


def prepare(jobs, check):
    config = plan()
    if not check:
        save(SPEC, config)
    elif config != json.loads(SPEC.read_bytes()):
        raise ValueError("Path design changed")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        excluded = pool.submit(exclusions)
        refits = list(pool.map(refit, train.load()))
        data = dict(protocol=digest(SPEC), exclude=excluded.result(), groups=refits)
    if not check:
        save(FILE, data)
        save(LOCK, dict(protocol=digest(SPEC), refits=digest(FILE)))
    elif data != json.loads(FILE.read_bytes()):
        raise ValueError("Training or hand exclusions changed")
    print("Rebuilt" if check else "Frozen", digest(LOCK), len(data["exclude"]), "excluded")


def inputs():
    if (plan() != json.loads(SPEC.read_bytes()) or
            json.loads(LOCK.read_bytes()) != dict(protocol=digest(SPEC), refits=digest(FILE))):
        raise ValueError("Changed supplemental inputs")
    return json.loads(FILE.read_bytes())


@lru_cache(maxsize=1)
def simulator():
    groups = {}
    for g, h in zip(train.load(), inputs()["groups"], strict=True):
        if (g["bonus"], g["seed"]) != (h["bonus"], h["seed"]):
            raise ValueError("Unmatched refit")
        groups[g["bonus"], g["seed"]] = g["weights"] | h["weights"]
    seeds = read()["sessions"]
    w = np.array([[groups[b, s][m] for m in MODES for s in seeds] for b in BONUSES])
    indices = {m: i * len(seeds) + np.arange(len(seeds)) for i, m in enumerate(MODES)}
    return arena.Arena(w, *(np.stack([indices[p[j]] for p in PAIRS]) for j in (0, 1)))


def play(keys):
    engine = simulator()
    kept, rows = [], []
    for k in keys:
        values = engine.paired(arena.deal(k))
        if values is not None:
            kept.append(k)
            rows.append(values)
    shape = (len(rows), *engine.shape[:-1], len(arena.FEATURES))
    return np.asarray(kept, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)


def summarize(task):
    j, values, n, draws, rng = task
    scores = values[..., :3].sum(axis=-1)
    totals = scores.sum(axis=1)
    alpha = .025 if j < 2 else .05
    return dict(net=trial.crossed(totals, n, alpha, draws, rng),
                win_delta=trial.crossed(values[..., 3].sum(axis=1), n, alpha, draws, rng),
                positive_groups=int((totals.sum(axis=0) > 0).sum()),
                by_bonus={str(b): float(scores[:, i].sum() / (2*n*totals.shape[1]))
                          for i, b in enumerate(BONUSES)})


def evaluate(jobs):
    data, config = inputs(), read()
    exclude = set(data["exclude"])
    n = SPAN[1] - len(exclude)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pieces = list(pool.map(play, arena.blocks(SPAN, exclude)))
        keys, rows = (np.concatenate(items) for items in zip(*pieces))
        if not np.all(np.diff(keys) > 0) or not exclude.isdisjoint(keys):
            raise ValueError("Unexpected replicated hands")
        records = pool.map(summarize, ((i, rows[:, :, i], n, config["draws"], config["rng"])
                                       for i in range(len(PAIRS))))
        results = dict(zip(map(trial.name, PAIRS), records, strict=True))
    return dict(lock=digest(LOCK), deals=n, trace=arena.trace(keys, rows), results=results)


def run(mode, jobs):
    if mode in ("prepare", "check"):
        prepare(jobs, mode == "check")
    if mode == "prepare":
        return
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    report = evaluate(jobs)
    if mode == "test":
        save(RESULT, report)
    elif report != json.loads(RESULT.read_bytes()):
        raise ValueError("Path results differ")
    print(mode, report["deals"], {k: v["net"] for k, v in report["results"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "test", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.mode, args.jobs)
