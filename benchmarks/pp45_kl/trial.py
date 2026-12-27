"""Dev-only selection, two independent natural holdouts and paired confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from benchmarks.pp45_adapt import followup
from benchmarks.pp45_adapt.trial import interval, rounded
from .arena import ARMS, FIELDS, OPPONENTS, R, RL, chunk
from .train import BETAS, BONUSES, HERE, MODELS, SEEDS, WINDOW, digest, records, save

DEV = (944000001, 32768)
HOLDOUTS = ((945000001, 262144), (946000001, 262144))
DEVELOPMENT = HERE / "development.json"
LOCK = HERE / "protocol.json"
REPORT = HERE / "results.json"
BOOT = 10000
RANDOM = 213806
SCALE = 2 * len(BONUSES) * R


def plan():
    records()
    if followup.freeze_plan() != json.loads(followup.FROZEN.read_bytes()):
        raise ValueError("Previous comparison changed")
    regions = [followup.FRESH] + [(s, WINDOW) for s in SEEDS] + [DEV, *HOLDOUTS]
    if any(a + size > b for (a, size), (b, _) in zip(regions, regions[1:])):
        raise ValueError("Overlapping deals")
    files = [MODELS, HERE / "arena.py", HERE / "trial.py",
             followup.FROZEN, followup.HERE / "breakdown.py"]
    return dict(dev=list(DEV), test=[list(s) for s in HOLDOUTS],
                files={p.name: digest(p) for p in files}, arms=list(ARMS), opponents=list(OPPONENTS),
                bonuses=list(BONUSES), training_seeds=list(SEEDS), bootstrap=BOOT, random=RANDOM,
                select="One positive beta maximizing average dev net change vs reference and V8. "
                       "Ties favor larger beta. No changes after freeze.",
                primary="Pooled natural holdouts. Selected vs reference in direct duels and "
                        "selected minus unpenalized vs the same reference. Both lower bounds > 0.",
                inference="One difference per deal after both seats, 4 bonuses, 3 replicas. "
                          "Two-sided paired 97.5% percentile intervals, Bonferroni family 95%.",
                diagnostics="Individual batches, V8 controls, other arms, win rate, decomposition, "
                            "KL and per-rule/per-replica splits are descriptive.")


def simultaneous(sums, count):
    """Resample whole-deal totals including all zero differences."""
    if len(sums) > count:
        raise ValueError("Wrong number of deals")
    values, freq = np.unique(np.append(sums, 0), return_counts=True)
    freq[values == 0] += count - len(sums) - 1
    rng = np.random.default_rng(RANDOM)
    # Sampling from the histogram is equivalent to sampling deals with replacement.
    draws = rng.multinomial(count, freq / count, size=BOOT) @ values
    bounds = np.quantile(draws / (count * SCALE), [.0125, .9875])
    return dict(mean=rounded(sums.sum() / (count * SCALE)), low=rounded(bounds[0]),
                high=rounded(bounds[1]), nonzero=int(np.count_nonzero(sums)))


def collect(spec, pool):
    first, count = spec
    tasks = [(first + i, min(2048, count - i)) for i in range(0, count, 2048)]
    blocks = list(pool.map(chunk, tasks))
    ids = np.concatenate([i for i, _, _ in blocks])
    if not np.all(np.diff(ids) > 0) or np.any(ids < first) or np.any(ids >= first + count):
        raise ValueError("Unpaired results")
    rows = np.concatenate([r for _, r, _ in blocks])
    drift = sum(d for _, _, d in blocks)
    trace = sha256(ids.astype("<i4").tobytes())
    trace.update(rows.astype("<i2").tobytes())
    return rows, drift, trace.hexdigest()


def summary(rows, drift, n, chosen=None):
    # Row axes: deal, opponent, bonus, policy, training repeat, component.
    totals = rows.sum(axis=(2, 4))
    if not np.array_equal(totals[..., 0], totals[..., 2:5].sum(axis=-1)):
        raise ValueError("Bad settlement")
    scenarios = {}
    for i, opp in enumerate(OPPONENTS):
        summary_by_arm = {}
        for j, name in enumerate(ARMS):
            values = totals[:, i, j] / SCALE
            summary_by_arm[name] = dict(net=interval(values[:, 0], n), win=interval(values[:, 1], n),
                                        **{label: rounded(values[:, k].sum() / n)
                                           for k, label in enumerate(FIELDS[2:], 2)})
        scenarios[opp] = summary_by_arm
    counts = drift[:, 0]
    kl = drift[:, 1:].reshape(len(BONUSES), len(RL), R).mean(axis=-1)
    if counts.min() <= 0:
        raise ValueError("No shared reference states")
    result = dict(deals=n, stored=len(rows), against=scenarios, kl_states=counts.astype(int).tolist(),
                  kl={name: rounded(kl[:, j].sum() / counts.sum()) for j, name in enumerate(RL)})
    if chosen is not None:
        k = ARMS.index(chosen)
        result["by_bonus"] = {str(b): {name: interval(rows[:, 0, i, j, :, 0].mean(axis=1) / 2, n)
                                       for j, name in enumerate(ARMS)} for i, b in enumerate(BONUSES)}
        result["by_seed"] = {str(s): interval(rows[:, 0, :, k, j, 0].mean(axis=1) / 2, n)
                             for j, s in enumerate(SEEDS)}
        result["vs_unpenalized"] = {
            opp: interval((totals[:, i, k, 0] - totals[:, i, 0, 0]) / SCALE, n)
            for i, opp in enumerate(OPPONENTS)}
    return result


def development(pool):
    config = plan()
    rows, drift, digest_rows = collect(DEV, pool)
    report = summary(rows, drift, DEV[1])
    score = {b: sum(report["against"][opp][f"beta-{b}"]["net"]["mean"]
                    for opp in OPPONENTS) / len(OPPONENTS) for b in BETAS[1:]}
    selected = max(score, key=lambda b: (score[b], b))
    return dict(config=config, digest=digest_rows, chosen=f"beta-{selected}", **report)


def protocol():
    dev = json.loads(DEVELOPMENT.read_bytes())
    if dev["config"] != plan() or dev["chosen"] not in RL[1:]:
        raise ValueError("Development setup changed")
    return dict(**dev["config"], development=digest(DEVELOPMENT), chosen=dev["chosen"])


def evaluate(pool):
    spec = protocol()
    if spec != json.loads(LOCK.read_bytes()):
        raise ValueError("Frozen experiment changed")
    name = spec["chosen"]
    batches, data, moments = [], [], []
    for split in HOLDOUTS:
        rows, drift, checksum = collect(split, pool)
        batches.append(dict(first=split[0], digest=checksum, **summary(rows, drift, split[1], name)))
        data.append(rows)
        moments.append(drift)
        print("Completed batch", split[0], split[1], "deals")
    n = sum(c for _, c in HOLDOUTS)
    rows = np.concatenate(data)
    del data
    joint = summary(rows, sum(moments), n, name)
    duel = rows[:, 0, :, :, :, 0].sum(axis=(1, 3))
    selected = duel[:, ARMS.index(name)]
    main = dict(vs_reference=simultaneous(selected, n),
                vs_unpenalized=simultaneous(selected - duel[:, 0], n))
    return dict(protocol=digest(LOCK), chosen=name, primary=main,
                passed=all(item["low"] > 0 for item in main.values()), batches=batches, pooled=joint)


def run(mode, jobs):
    if mode == "freeze":
        spec = protocol()
        save(LOCK, spec)
        print("Frozen", spec["chosen"], digest(LOCK))
        return
    if mode == "dev" and DEVELOPMENT.exists() or mode == "test" and REPORT.exists():
        raise FileExistsError("Use check to reproduce existing reports")
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if mode == "dev":
            dev = development(pool)
            save(DEVELOPMENT, dev)
            print("Development", dev["chosen"], dev["kl"])
            for name in ARMS:
                print(name, [dev["against"][opp][name]["net"]["mean"] for opp in OPPONENTS])
            return
        if mode == "check" and development(pool) != json.loads(DEVELOPMENT.read_bytes()):
            raise ValueError("Dev replay differs")
        result = evaluate(pool)
    if mode == "test":
        save(REPORT, result)
    elif result != json.loads(REPORT.read_bytes()):
        raise ValueError("Holdout replay differs")
    print(mode, result["primary"], "passed", result["passed"], round(perf_counter() - started, 2), "s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("dev", "freeze", "test", "check"))
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    run(args.mode, args.jobs)
