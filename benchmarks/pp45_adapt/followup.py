"""A fresh paired holdout for the self-play residual. Never select on the final deals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json

import numpy as np

from research.pp45.adapt import choose, initial, inputs, situation
from research.pp45.transfer import baseline, candidates
from pp45.engine import deal
from pp45.player import View

from .arena import OPPONENTS
from .calibrate import FILE, PENALTIES, design
from .train import BONUSES, HERE, REPEATS, digest, load, quad, save, scores
from .trial import BOOT, DEV, RESULTS, RNG, TEST, bootstrap, interval, protocol, LOCK

FRESH = (937000001, 131072)
DEVELOPMENT = HERE / "calibration_dev.json"
FROZEN = HERE / "calibration_protocol.json"
REPORT = HERE / "calibration_results.json"


@lru_cache(maxsize=4)
def bank(b):
    records = [r for r in json.loads(FILE.read_bytes())["runs"] if r["bonus"] == b]
    if [r["seed"] for r in records] != list(REPEATS):
        raise ValueError("Wrong training seeds")
    coefficients = np.stack([r["coefficients"] for r in records], axis=1)
    return initial(load(), "zero", b, 0), coefficients


def branch(state, seat, b, opponent, head, weights, active):
    """Index 0 is the unmodified hypernetwork. Other indices use fixed correction vectors."""
    while state.winner is None:
        v = View.from_state(state)
        if v.seat != seat or situation(v):
            move = (baseline(v, "v8") if v.seat != seat and opponent == "v8" and not situation(v)
                    else choose(v, b, head))
        else:
            ids = candidates(v)
            move = ids[0]
            if len(ids) > 1:
                phi, prior = design(head, inputs(v, ids, True))
                gains = prior + weights[active] @ phi.T
                picks = np.argmax(np.column_stack((np.zeros(len(active)), gains)), axis=1)
                if not np.all(picks == picks[0]):
                    for p in np.unique(picks):
                        child = state.play(v.actions[ids[p]])
                        yield from branch(child, seat, b, opponent, head, weights, active[picks == p])
                    return
                move = ids[picks[0]]
        state = state.play(v.actions[move])
    yield active, state


def outcomes(start, seat, b, opponent, penalties):
    head, coefficients = bank(b)
    w = coefficients[[PENALTIES.index(p) for p in penalties]]
    weights = np.vstack((np.zeros(w.shape[-1]), w.reshape(-1, w.shape[-1])))
    ends = [None] * len(weights)
    for active, state in branch(start, seat, b, opponent, head, weights, np.arange(len(ends))):
        for i in active:
            ends[i] = state
    return ends


def chunk(args):
    first, size, penalties = args
    shape = (len(penalties), len(OPPONENTS), len(BONUSES), len(REPEATS), 3)
    result, seeds = [], []
    for seed in range(first, first + size):
        start = deal(seed)
        seats = [i for i, h in enumerate(start.hands) if quad(h)]
        if not seats:
            continue
        totals = np.zeros(shape, dtype="<i2")
        for seat in seats:
            for i, b in enumerate(BONUSES):
                for j, opp in enumerate(OPPONENTS):
                    ref, *others = outcomes(start, seat, b, opp, penalties)
                    for k, end in enumerate(others):
                        if end is not ref:
                            p, r = divmod(k, len(REPEATS))
                            totals[p, j, i, r] += (scores(end, b)[seat] - scores(ref, b)[seat],
                                                   int(end.winner == seat) - int(ref.winner == seat),
                                                   end.history != ref.history)
        if np.any(totals):
            seeds.append(seed)
            result.append(totals)
    return np.asarray(seeds, dtype="<i4"), np.asarray(result, dtype="<i2").reshape((-1, *shape))


def summarize(rows, count, test):
    scale = 2 * len(BONUSES) * len(REPEATS)
    totals = rows.sum(axis=(2, 3))
    result = {}
    for j, opp in enumerate(OPPONENTS):
        net = totals[:, j, 0]
        result[opp] = dict(net=bootstrap(net, count, scale) if test else interval(net / scale, count),
                           win=interval(totals[:, j, 1] / scale, count),
                           changed=round(float(totals[:, j, 2].sum() / (scale * count)), 8))
    result["duel_by_bonus"] = {str(b): interval(rows[:, 0, i, :, 0].mean(axis=1) / 2, count)
                               for i, b in enumerate(BONUSES)}
    result["duel_by_seed"] = {str(s): interval(rows[:, 0, :, i, 0].mean(axis=1) / 2, count)
                              for i, s in enumerate(REPEATS)}
    return result


def evaluate(split, penalties, jobs):
    start, n = split
    tasks = [(start + i, min(1024, n - i), penalties) for i in range(0, n, 1024)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        blocks = list(pool.map(chunk, tasks))
    seeds, rows = (np.concatenate(items) for items in zip(*blocks))
    if not np.all(np.diff(seeds) > 0):
        raise ValueError("Invalid seeds")
    trace = sha256(seeds.astype("<i4").tobytes())
    trace.update(rows.astype("<i2").tobytes())
    return dict(deals=n, paired_sha256=trace.hexdigest(),
                trials={str(p): summarize(rows[:, k], n, split == FRESH)
                        for k, p in enumerate(penalties)})


def setup():
    if json.loads(LOCK.read_bytes()) != protocol() or TEST[0] + TEST[1] > FRESH[0]:
        raise ValueError("Main protocol changed or reused seeds")
    record = json.loads(FILE.read_bytes())
    if (record["first_trial"] != digest(RESULTS) or record["source"] != digest(HERE / "calibrate.py")
            or record["penalties"] != list(PENALTIES)):
        raise ValueError("Stale corrections")
    return dict(primary_protocol=digest(LOCK), corrections=digest(FILE), code=digest(HERE / "followup.py"),
                dev=list(DEV), fresh=list(FRESH), bootstrap=BOOT, random_seed=RNG,
                selection="Maximize mean direct duel net on dev across three penalties. Break ties by larger penalty.",
                primary="On new deals, direct duel vs zero. Average both seats, four bonuses and three "
                        "replicates per deal. 95% percentile bootstrap lower bound > 0. V8 descriptive.")


def freeze_plan():
    record = json.loads(DEVELOPMENT.read_bytes())
    if record["config"] != setup():
        raise ValueError("Development inputs changed")
    best = max(PENALTIES, key=lambda p: (record["trials"][str(p)]["zero"]["net"]["mean"], p))
    return dict(**setup(), development=digest(DEVELOPMENT), penalty=best)


def run(mode, jobs):
    if mode == "dev":
        if DEVELOPMENT.exists():
            raise FileExistsError(DEVELOPMENT)
        report = dict(config=setup(), **evaluate(DEV, PENALTIES, jobs))
        save(DEVELOPMENT, report)
        for k, v in report["trials"].items():
            print(k, v["zero"]["net"], v["v8"]["net"])
        return
    plan = freeze_plan()
    if mode == "freeze":
        save(FROZEN, plan)
        print(plan)
        return
    if json.loads(FROZEN.read_bytes()) != plan:
        raise ValueError("Calibration protocol changed")
    if mode == "test" and REPORT.exists():
        raise FileExistsError(REPORT)
    if mode == "check" and dict(config=setup(), **evaluate(DEV, PENALTIES, jobs)) != json.loads(DEVELOPMENT.read_bytes()):
        raise ValueError("Development replay differs")
    penalty = plan["penalty"]
    result = evaluate(FRESH, (penalty,), jobs)
    main = result["trials"][str(penalty)]["zero"]["net"]
    report = dict(protocol=digest(FROZEN), passed=main["low"] > 0, **result)
    if mode == "test":
        save(REPORT, report)
    elif report != json.loads(REPORT.read_bytes()):
        raise ValueError("Calibration replay differs")
    print("Residual", penalty, main, "passed", report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "freeze", "test", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.jobs)
