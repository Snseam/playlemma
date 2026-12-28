"""Predeclare a new replication after inspecting the main by-bonus results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json

from . import train, trial
from .arena import deal
from .train import BONUSES, HERE, digest, save

SPEC = HERE / "replication_protocol.json"
FILE = HERE / "replication_policies.json"
FIRST = 1061000001
TEST = (1079000001, 262144)
RULE = {1: "double", 2: "double", 6: "half", 9: "half"}
OPPONENTS = ("target", "fixed")


def hands(state):
    return bytes(sum(sorted(state.hands), ()))


def training(seed):
    return [hands(s) for _, s in islice(train.selected(seed), train.ROUNDS * train.DEALS)]


def scan(seen, first, count):
    """Reject repeats by both players' unordered rank hands, ignoring seat and turn."""
    rejected = []
    for seed in range(first, first + count):
        key = hands(deal(seed))
        if key in seen:
            rejected.append(seed)
        seen.add(key)
    return rejected


def plan():
    trial.verify()
    if json.loads(trial.RESULT.read_bytes())["lock"] != digest(trial.LOCK):
        raise ValueError("Missing main result")
    if train.HOLDOUTS[-1][0] + train.HOLDOUTS[-1][1] > FIRST:
        raise ValueError("Overlapping seeds")
    seen = {key for s in train.SEEDS for key in training(s)}
    scan(seen, *train.AUDIT)
    duplicate = [scan(seen, *split) for split in train.HOLDOUTS]
    scan(seen, *train.SANITY)
    # Also exclude the previous study that supplied the target values.
    for s in train.prior.SEEDS:
        seen.update(training(s))
    for split in (train.prior.PROBE, train.prior.SANITY, *train.prior.TEST,
                  train.matched.AUDIT, train.matched.HOLDOUT):
        scan(seen, *split)
    seeds = []
    for seed in range(FIRST, TEST[0], 1000000):
        if seed + train.WINDOW > TEST[0]:
            break
        keys = training(seed)
        if len(set(keys)) != len(keys) or not seen.isdisjoint(keys):
            continue
        seeds.append(seed)
        seen.update(keys)
        if len(seeds) == len(train.SEEDS):
            break
    if len(seeds) != len(train.SEEDS):
        raise ValueError("Insufficient fresh training windows")
    return dict(main=digest(trial.LOCK), results=digest(trial.RESULT), source=digest(HERE / "split.py"),
                main_duplicates=duplicate, training_seeds=seeds, holdout=list(TEST),
                exclude=scan(seen, *TEST), mapping={str(k): v for k, v in RULE.items()},
                comparisons=list(OPPONENTS), draws=train.prior.DRAWS, rng=train.prior.RNG,
                design="Exploratory replication motivated by the main per-bonus breakdown. "
                       "No pooling. Use twice the target for bonuses 1 and 2, half for 6 and 9. "
                       "Refit on fresh deals. Both net lower bounds must be positive against "
                       "standard target and fixed beta, same crossed 97.5% intervals. Exclude "
                       "repeated hands before play, including main and pp45_dynamic splits. "
                       "No filtering of outcomes. Original main result stays unchanged.")


def fit(task):
    g = train.train_group(task)
    b = g["bonus"]
    # Use the identical frozen training implementation, retain only required arms.
    return dict(bonus=b, seed=g["seed"], deals=g["deals"],
                weights={m: g["weights"][m] for m in (*OPPONENTS, RULE[b])},
                batches={m: g["batches"][m] for m in (*OPPONENTS, RULE[b])})


def read():
    config = json.loads(SPEC.read_bytes())
    data = json.loads(FILE.read_bytes())
    if (data["protocol"] != digest(SPEC) or config["source"] != digest(HERE / "split.py")
            or config["main"] != digest(trial.LOCK) or config["results"] != digest(trial.RESULT)):
        raise ValueError("Changed replication inputs")
    return config, data["groups"]


def run(mode, jobs):
    if mode == "train" and (SPEC.exists() or FILE.exists()):
        raise FileExistsError("Use check to replay")
    config = plan()
    if mode == "train":
        save(SPEC, config)
    elif read()[0] != config:
        raise ValueError("Changed deal partition")
    print("Replication plan", digest(SPEC), config["training_seeds"], len(config["exclude"]))
    tasks = [(b, s) for s in config["training_seeds"] for b in BONUSES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        groups = list(pool.map(fit, tasks))
    if mode == "train":
        save(FILE, dict(protocol=digest(SPEC), groups=groups))
    elif read()[1] != groups:
        raise ValueError("Changed refit")
    print(mode, len(groups), "replication groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
