"""Bounded, paired PP45 training on public decisions from the training draw only."""
from random import Random

import numpy as np
from gpu.sample_fast import sample_hands
from pp45.engine import deal
from pp45.player import View

from . import RULES, league, policies, pp_policy as policy
from .store import digest

INTERNAL_LIMIT = 192
WORLDS = 24
# Name, extra value of a win, ridge strength, maximum percent of changed decisions.
OBJECTIVES = (("phase_net", 0., 20., 1), ("phase_win", 3., 10., 2))


def authorize(row):
    if (row.get("research") is not True or row.get("training") is not True
            or row.get("status") != "complete" or row.get("practice") is not False
            or row.get("rules", RULES) != RULES or type(row.get("seed")) is not int
            or type(row.get("seat")) is not int or row["seat"] not in (0, 1)
            or not isinstance(row.get("moves"), list)):
        raise ValueError("unauthorized training trajectory")
    end = league.replay(row["seed"], row["moves"])
    if (("win" in row and row["win"] is not (end.winner == row["seat"]))
            or ("net" in row and row["net"] != end.scores[row["seat"]])):
        raise ValueError("external settlement mismatch")


def _label(view, ids, vectors, chosen):
    hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, WORLDS)
    if len(hands) < 8:
        return []
    # Both actions and all alternatives see exactly the same physical draws.
    with policies.NATIVE:
        result = policies.rollout(view, ids, hands)
    labels = []
    for j, vector in enumerate(vectors):
        if j != chosen:
            net, sign = (result[j] - result[chosen]).mean(axis=1)
            x = [a - b for a, b in zip(vector, vectors[chosen], strict=True)]
            labels.append((x, float(net), float(sign / 2)))
    return labels


def _trajectory(task):
    spec, seed, steps, seat = task
    state = deal(seed)
    pools = {s: [] for s in policy.STAGES}
    rng = Random(seed ^ 0x50503435)
    for i in steps:
        view = View.from_state(state)
        if seat is None or seat == view.seat:
            with policies.NATIVE:
                scores = policy.native(view, policies.components()[0])
                if scores:
                    base = policies.base_action(view, spec)
                    ids, vectors = policy.menu(view, base, scores)
                    if len(ids) > 1:
                        stage = policy.stage(view)
                        chosen = policy.pick(spec["phased"][stage], vectors)
                        pools[stage].append((view, ids, vectors, chosen))
        state = state.play(view.actions[i])
    result = {}
    for stage, pool in pools.items():
        if pool:
            # One sampled position per stage per deal. Never compare a real
            # match settlement to a simulated alternative.
            labels = _label(*rng.choice(pool))
            menus = [(v, i) for _, _, v, i in pool] if seat is None else []
            result[stage] = (menus, labels)
    return result


def _bound(weights):
    w = np.clip(weights, -20., 20.).round(10).tolist()
    w[0] = min(-policy.MIN_COST, w[0])
    w[1] = max(policy.MIN_GAP_WEIGHT, w[1])
    return w


def _calibrate(prior, weights, menus, percent):
    budget = len(menus) * percent // 100
    if not budget:
        return prior
    # Raise the cost of leaving the root. Existing overrides may disappear,
    # so measure actual changes relative to the parent, including reversions.
    gains = sorted((max(policy.score(weights, x) for x in xs[1:])
                    for xs, chosen in menus if chosen == 0), reverse=True)
    if len(gains) > budget and gains[budget] > 0:
        weights[0] = max(-20., round(weights[0] - gains[budget] - 1e-9, 10))
    for _ in range(10):
        changes = sum(policy.pick(weights, xs) != chosen for xs, chosen in menus)
        if changes <= budget:
            return weights if changes else prior
        weights = _bound((np.asarray(prior) + weights) / 2)
    return prior


def _fit_stage(prior, labels, menus, bonus, ridge, percent):
    if not labels or not menus:
        return prior
    x, net, win = map(np.asarray, zip(*labels))
    target = net + bonus * win
    if not np.any(target):
        return prior
    coef = np.linalg.solve(x.T @ x + ridge * np.eye(len(prior)), x.T @ target + ridge * np.asarray(prior))
    return _calibrate(prior, _bound(coef), menus, percent)


def fit(old, records, external, *, deep=False, pool=None, check_stop=None):
    """Return optional, behaviorally distinct snapshots and replayable diagnostics."""
    for row in external:
        authorize(row)
    head = old.get("phased") or dict(base="deep" if deep else "late",
                                    **{s: list(policy.ZERO) for s in policy.STAGES})
    spec = dict(old, phased=head)
    policies.validate(spec)
    tasks = [(spec, row["seed"], row["game"]["steps"], None) for row in records[:INTERNAL_LIMIT]]
    internal = len(tasks)
    tasks += [(spec, row["seed"], row["moves"], row["seat"]) for row in external]
    menus = {s: [] for s in policy.STAGES}
    labels = {s: [] for s in policy.STAGES}
    stages = {s: dict(selfplay_positions=0, external_positions=0) for s in policy.STAGES}
    run = pool.map if pool is not None else map
    for start in range(0, len(tasks), 8):
        if check_stop:
            check_stop()
        for i, result in enumerate(run(_trajectory, tasks[start:start+8]), start):
            for s, (calibration, pairs) in result.items():
                menus[s].extend(calibration)
                if pairs:
                    labels[s].extend(pairs)
                    stages[s]["selfplay_positions" if i < internal else "external_positions"] += 1
    for s, stats in stages.items():
        stats.update(calibration_positions=len(menus[s]), training_pairs=len(labels[s]))
    models, audits = {}, {}
    seen = {tuple(chosen for s in policy.STAGES for _, chosen in menus[s])}
    for name, bonus, ridge, percent in OBJECTIVES:
        fitted, changes, signature = dict(head), {}, []
        for s in policy.STAGES:
            fitted[s] = _fit_stage(head[s], labels[s], menus[s], bonus, ridge, percent)
            choices = [policy.pick(fitted[s], xs) for xs, _ in menus[s]]
            changes[s] = sum(i != j for i, (_, j) in zip(choices, menus[s], strict=True))
            signature.extend(choices)
        accepted = tuple(signature) not in seen
        audits[name] = dict(changes=changes, cap_percent=percent, accepted=accepted)
        if accepted:
            seen.add(tuple(signature))
            models[name] = dict(spec, phased=fitted)
    return models, dict(selfplay_games=internal, external_games=len(external), stages=stages,
                        max_worlds=WORLDS, labels_sha=digest(labels), calibration=audits)
