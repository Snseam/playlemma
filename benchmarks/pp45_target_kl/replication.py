"""Independent head-to-heads for the rule-dependent target hypothesis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np

from . import arena, split, train, trial
from .train import BONUSES, HERE, PAIRS, digest, prior, save

LOCK = HERE / "replication_lock.json"
RESULT = HERE / "replication_results.json"


def lock():
    trial.verify()
    config, groups = split.read()
    keys = [(b, s) for s in config["training_seeds"] for b in BONUSES]
    if [(g["bonus"], g["seed"]) for g in groups] != keys:
        raise ValueError("Unpaired policies")
    return {p.name: digest(p) for p in (split.SPEC, split.FILE, HERE / "replication.py")}


@lru_cache(maxsize=1)
def tournament():
    config, groups = split.read()
    engine = arena.Matches()
    # Preserve the tested player/seat indexing but replace every weight.
    engine.weights.fill(0)
    seeds = config["training_seeds"]
    for group in groups:
        i = BONUSES.index(group["bonus"])
        k = seeds.index(group["seed"])
        for mode, weights in group["weights"].items():
            engine.weights[i, train.PLAYERS.index(mode) * len(seeds) + k] = weights
    indices = [[PAIRS.index((split.RULE[b], m)) for m in split.OPPONENTS] for b in BONUSES]
    return engine, np.arange(len(BONUSES))[:, None], np.array(indices), set(config["exclude"])


def chunk(task):
    engine, bonuses, pairs, excluded = tournament()
    first, n = task
    keys, rows = [], []
    for seed in range(first, first + n):
        if seed not in excluded:
            values = engine.paired(arena.deal(seed))
            if values is not None:
                row = values[bonuses, pairs]
                if row.any():
                    keys.append(seed)
                    rows.append(row)
    shape = (len(keys), len(BONUSES), len(split.OPPONENTS), prior.R, len(arena.FEATURES))
    return np.asarray(keys, dtype="<i4"), np.asarray(rows, dtype="<i2").reshape(shape)


def sensitivity(duplicates):
    """Remove repeat rank hands from the main point estimates only."""
    main = json.loads(trial.RESULT.read_bytes())["pooled"]
    n = main["deals"]
    removed = np.zeros((*arena.SHAPE[:-1], len(arena.FEATURES)), dtype=np.int64)
    for seed in duplicates:
        row = arena.matches().paired(arena.deal(seed))
        if row is not None:
            removed += row
    adjusted = {}
    for pair in train.PRIMARY:
        key = trial.name(pair)
        # The saved per-game mean is rounded to 8 decimals. At N*96 < 1e8
        # its integer numerator is unambiguous. Keep the original inference.
        if n * trial.SCALE >= 10**8:
            raise ValueError("Insufficient precision")
        total = round(main["matches"][key]["net"]["mean"] * n * trial.SCALE)
        diff = removed[:, PAIRS.index(pair), :, :3].sum()
        adjusted[key] = prior.rounded((total - diff) / ((n - len(duplicates)) * trial.SCALE))
    return dict(excluded=len(duplicates), retained=n - len(duplicates), net=adjusted)


def evaluate(jobs):
    if json.loads(LOCK.read_bytes()) != lock():
        raise ValueError("Replication inputs changed")
    config, _ = split.read()
    first, n = split.TEST
    count = n - len(config["exclude"])
    tasks = [(first + i, min(2048, n - i)) for i in range(0, n, 2048)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pieces = list(pool.map(chunk, tasks))
    keys, rows = (np.concatenate(items) for items in zip(*pieces))
    if (not np.all(np.diff(keys) > 0) or np.any(keys < first) or np.any(keys >= first + n)
            or np.isin(keys, config["exclude"]).any()):
        raise ValueError("Invalid replication split")
    trace = sha256(keys.tobytes())
    trace.update(rows.tobytes())
    results = {}
    for j, opponent in enumerate(split.OPPONENTS):
        values = rows[:, :, j]
        net = values[..., :3].sum(axis=-1)
        per_group = net.sum(axis=1)
        results[opponent] = dict(
            net=prior.crossed(per_group, count),
            win_delta=prior.crossed(values[..., 3].sum(axis=1), count),
            positive_groups=int((per_group.sum(axis=0) > 0).sum()),
            components={k: prior.rounded(values[..., i].sum() / (count * trial.SCALE))
                        for i, k in enumerate(arena.FEATURES[:3])},
            by_bonus={str(b): prior.interval(net[:, i].mean(axis=1) / 2, count)
                      for i, b in enumerate(BONUSES)},
            by_seed={str(s): prior.interval(per_group[:, i] / (2 * len(BONUSES)), count)
                     for i, s in enumerate(config["training_seeds"])})
    return dict(lock=digest(LOCK), paired_sha256=trace.hexdigest(), deals=count,
                passed=all(row["net"]["low"] > 0 for row in results.values()),
                main_sensitivity=sensitivity(sum(config["main_duplicates"], [])), matches=results)


def run(mode, jobs):
    if mode == "freeze":
        save(LOCK, lock())
        print("Frozen", digest(LOCK))
        return
    if mode == "test" and RESULT.exists():
        raise FileExistsError(RESULT)
    result = evaluate(jobs)
    if mode == "test":
        save(RESULT, result)
    elif result != json.loads(RESULT.read_bytes()):
        raise ValueError("Replication results differ")
    print(mode, result["deals"], result["main_sensitivity"],
          {m: r["net"] for m, r in result["matches"].items()}, result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
