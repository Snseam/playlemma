"""Predeclare the experiment, then measure on new rules, new deals and a new opponent."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from statistics import NormalDist

import numpy as np

from research.pp45.bonus import prepare
from research.pp45.transfer import ARCHIVE, WEIGHTS, baseline, candidates, features
from pp45.engine import deal
from pp45.player import View
from .data import PLAN, endings, scores
from .train import HERE, MODELS, digest, load, save

FREEZE = HERE / "protocol.json"
RESULTS = HERE / "results.json"
ARMS = ("e7", "locked", "direct", "hyper")
ROOT = HERE.parents[1]


def protocol():
    files = [HERE / f for f in ("data.py", "train.py", "trial.py", "models.json")]
    files += [ROOT / "research/pp45" / f for f in ("bonus.py", "transfer.py")]
    files += [ARCHIVE / f for f in ("pp45/engine.py", "pp45/player.py", "pp45/belief.py",
                                   "compact/policy.py", "challenge/student.py", "challenge/student.cpp",
                                   "challenge/encode.hpp", "challenge/rules.hpp")]
    files += [ARCHIVE / name for name, _ in WEIGHTS.values()]
    return dict(plan=PLAN, arms=list(ARMS), opponent="v8-6 pure", objective="net",
                primary="Mean net over test bonuses and both seats by deal. Hyper must beat "
                        "all three controls with Bonferroni two-sided 95% familywise intervals.",
                method="Paired normal intervals. Treat the four test bonuses as fixed strata. "
                       "Locked uses the trained hyper head materialized at 10 on all rules.",
                auxiliary="Win rate, individual bonuses and exact endings are descriptive.",
                sha256={str(p.relative_to(ROOT)): digest(p) for p in files})


def adapters(models, bonuses):
    locked = models["hyper"].bind(10)
    return {(j, k): a for j, b in enumerate(bonuses)
            for k, a in enumerate((None, locked, models["direct"].bind(b), models["hyper"].bind(b)))}


def matches(state, seat, arms):
    """Run identical prefixes once. Split immediately when a policy deviates."""
    while state.winner is None:
        v = View.from_state(state)
        if v.seat != seat:
            action = baseline(v, "v8")
        else:
            ids = candidates(v)
            action = ids[0]
            if len(ids) > 1:
                x = features(v, ids)
                groups = defaultdict(dict)
                for key, actor in arms.items():
                    choice = ids[actor.select(x)] if actor else action
                    groups[choice][key] = actor
                if len(groups) > 1:
                    for i, subset in groups.items():
                        yield from matches(state.play(v.actions[i]), seat, subset)
                    return
                action = next(iter(groups))
        state = state.play(v.actions[action])
    yield arms.keys(), state


def interval(values, comparisons=1):
    # Input is one contrast per independent deal, never one per seat or per bonus.
    mean = values.mean()
    half = NormalDist().inv_cdf(1 - .025 / comparisons) * values.std(ddof=1) / np.sqrt(len(values))
    return dict(mean=round(float(mean), 7), low=round(float(mean - half), 7),
                high=round(float(mean + half), 7), nonzero=int(np.count_nonzero(values)))


def summarize(values, comparisons=1):
    # Axes: deal, strategy, (net, win, changed trajectory).
    report = {}
    for k, kind in enumerate(ARMS):
        net, win, changed = values[:, k].mean(axis=0)
        item = dict(net=round(float(net), 7), win=round(float(win), 7),
                    changed=round(float(changed), 7))
        if kind != "hyper":
            delta = values[:, -1] - values[:, k]
            item.update(hyper_net_gain=interval(delta[:, 0], comparisons),
                        hyper_win_gain=interval(delta[:, 1]))
        report[kind] = item
    return report


def arena(spec, arms):
    bonuses = spec["bonuses"]
    results = np.empty((spec["deals"], 2, len(bonuses), len(ARMS), 3), dtype=np.int16)
    trace = sha256()
    for n in range(spec["deals"]):
        initial = deal(spec["first"] + n)
        for seat in (0, 1):
            outcomes = {key: s for keys, s in matches(initial, seat, arms) for key in keys}
            if outcomes.keys() != arms.keys():
                raise ValueError("Missing arm")
            base = outcomes[0, 0].history
            # Store a reproducible digest of all terminal trajectories, including seats.
            histories = {}
            for (j, k), end in outcomes.items():
                if end.history not in histories:
                    histories[end.history] = sha256(repr(end.history).encode()).digest()
                trace.update(bytes((seat, j, k)) + histories[end.history])
                results[n, seat, j, k] = (scores(end, bonuses[j])[seat], end.winner == seat,
                                          end.history != base)
    by_deal = results.mean(axis=1)
    overall = summarize(by_deal.mean(axis=1), len(ARMS) - 1)
    passed = all(overall[k]["hyper_net_gain"]["low"] > 0 for k in ARMS[:-1])
    return dict(deals=len(results), games_per_arm_rule=2 * len(results), passed=passed,
                history_sha256=trace.hexdigest(), overall=overall,
                by_bonus={str(b): summarize(by_deal[:, j]) for j, b in enumerate(bonuses)})


def exact(split, arms):
    bonuses = PLAN[split]["bonuses"]
    losses = []
    for v in endings(split):
        table = prepare(v)
        ids = candidates(v)
        x = features(v, ids)
        row = []
        for j, bonus in enumerate(bonuses):
            _, values = table.evaluate(bonus)
            best = max(values)
            picks = [ids[0] if a is None else ids[a.select(x)]
                     for a in (arms[j, k] for k in range(len(ARMS)))]
            row.append([float(best - values[i]) for i in picks] +
                       [float(best - max(values[i] for i in ids))])
        losses.append(row)
    losses = np.asarray(losses)

    def stats(rows):
        return {key: dict(regret=round(float(rows[..., k].mean()), 7),
                          optimal=round(float((rows[..., k] == 0).mean()), 7))
                for k, key in enumerate((*ARMS, "best_in_shortlist"))}
    return dict(hands=len(losses), overall=stats(losses),
                by_bonus={str(b): stats(losses[:, j]) for j, b in enumerate(bonuses)})


def evaluate(split):
    spec = PLAN[split]
    arms = adapters(load(), spec["bonuses"])
    report = dict(exact=exact(split, arms), arena=arena(spec, arms))
    print(json.dumps({k: v["overall"] for k, v in report.items()}, indent=2))
    return report


def run(command):
    if command == "dev":
        evaluate("dev")
        return
    if command == "freeze":
        load(MODELS)
        save(FREEZE, protocol())
        return
    if json.loads(FREEZE.read_bytes()) != protocol():
        raise ValueError("Frozen protocol or inputs changed")
    if command == "test" and RESULTS.exists():
        raise FileExistsError("Use check to reproduce the existing experiment")
    result = dict(protocol=digest(FREEZE), **evaluate("test"))
    if command == "test":
        save(RESULTS, result)
    elif result != json.loads(RESULTS.read_bytes()):
        raise ValueError("Evaluation differs from the frozen result")
    print("Passed net criterion:", result["arena"]["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("dev", "freeze", "test", "check"))
    run(cli.parse_args().command)
