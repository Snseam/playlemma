"""Learn target choices from greedy counterfactual duels on development hands only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from research.pp45 import learned_kl as learner
from . import arena, examples
from .design import GRID, HERE, SPEC, TEACH, digest, exclusions, save

MODEL = HERE / "selector.json"


def plan():
    return {p.name: digest(p) for p in (SPEC, examples.RECORD, HERE / "fit.py", HERE / "arena.py")}


@lru_cache(maxsize=1)
def simulator():
    return arena.Arena.teaching(examples.load()["weights"])


def play(seeds):
    engine = simulator()
    totals = np.zeros(engine.shape[:-1], dtype="<i8")
    for k in seeds:
        delta = engine.paired(arena.deal(k))
        if delta is not None:
            totals += delta[..., :3].sum(axis=-1)
    return totals


def choose(scores):
    return np.asarray(GRID)[np.argmax(scores, axis=-1)].tolist()


def train(jobs):
    config = plan()
    data = examples.load()
    exclude = exclusions(TEACH)
    n = TEACH[1] - len(exclude)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        blocks = list(pool.map(play, arena.blocks(TEACH, exclude)))
    totals = np.sum(blocks, axis=0)
    scores = totals / (2 * n)
    model = learner.learn(data["features"], scores)
    per_rule = scores.mean(axis=(1, 2))
    # Stability diagnostic only. The hands used for scoring are shared here.
    omit = [choose(np.delete(scores, j, axis=1).mean(axis=(1, 2))) for j in range(scores.shape[1])]
    return dict(files=config, development_deals=n, block_digest=sha256(np.stack(blocks).tobytes()).hexdigest(),
                totals=totals.tolist(), by_rule=per_rule.tolist(), realized_kl=data["kl"].mean(axis=(1,2)).tolist(),
                model=model, selected={m: choose(model[m]) for m in ("global", "rule", "stage")},
                omit_one_trajectory=omit)


def read():
    data = json.loads(MODEL.read_bytes())
    if data["files"] != plan():
        raise ValueError("Changed target learner")
    model = learner.learn(examples.load()["features"],
                          np.asarray(data["totals"]) / (2 * data["development_deals"]))
    if model != data["model"]:
        raise ValueError("Target fit changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.mode == "train" and MODEL.exists():
        raise FileExistsError(MODEL)
    start = perf_counter()
    report = train(args.jobs)
    if args.mode == "train":
        save(MODEL, report)
    elif report != read():
        raise ValueError("Development matches changed")
    print(args.mode, report["selected"], round(perf_counter() - start, 2), "s")
