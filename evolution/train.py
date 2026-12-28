"""Train a conditional range model and evolve a finite search program."""
from collections import Counter
from random import Random

import numpy as np
from compact.nine import finish
from gpu.sample_fast import sample_hands
from pp45.engine import deal
from pp45.player import View
from v13.evidence import evidence

from . import policies, pp_train
from .league import blocks, check_game, game
from .store import digest


def _selfplay(task):
    home, seed, pool, limits = task
    rng = Random(seed ^ 0xDA217)
    versions = rng.choices(pool, k=2)
    result = game(home, seed, versions, 0, {}, limits["step_ms"], limits["game_ms"])
    return dict(seed=seed, versions=versions, game=result)


def selfplay(pool, home, folder, seeds, control, parent, limits, deadline):
    # Two fast opponents supply broad coverage. Retain the last development winner
    # even if it was rejected for promotion. This is never the confirmation pool.
    mixed = ["pure", "pure", "strict", "strict", control, parent, "specialist"]
    jobs = [(home, s, mixed, limits) for s in seeds]
    data = blocks(pool, home, folder, jobs, _selfplay, deadline, 64)
    if len(data) != len(seeds):
        raise ValueError("training incomplete")
    steps = 0
    for seed, row in zip(seeds, data):
        if row["seed"] != seed or not all(v in mixed for v in row["versions"]):
            raise ValueError("training data mismatch")
        steps += check_game(seed, row["game"], 0)
    return data, dict(deals=len(data), games=len(data), steps=steps, digest=digest(data),
                      seats=dict(Counter(v for r in data for v in r["versions"])))


def examples(records, external):
    """One private positive and fifteen legal negatives. No privileged inference features."""
    x, validation = [], []
    for index, row in enumerate(records + external):
        internal = index < len(records)
        if not internal:
            pp_train.authorize(row)
        steps = row["game"]["steps"] if internal else row["moves"]
        s = deal(row["seed"])
        for i in steps:
            v = View.from_state(s)
            if (v.opp_n in (2, 3) and len(v.actions) > 1 and finish(v, True) is None
                    and (internal or s.turn == row["seat"])):
                negative = sample_hands(v.hand, v.opp_n, v.history, v.seat, 15)
                if len(negative) == 15:
                    x.append(evidence(v, (s.hands[1-s.turn],) + tuple(negative)))
                    validation.append(internal and index % 5 == 0)
            s = s.play(v.actions[i])
    if len(x) < 8 or len(x)-sum(validation) < 4:
        raise ValueError("too few non-forced 2/3-card positions, increase training deals")
    return np.asarray(x), np.asarray(validation)


def _softmax(logits):
    u = np.exp(logits - logits.max(axis=1, keepdims=True))
    return u / u.sum(axis=1, keepdims=True)


def fit(x, prior, ridge, teacher=0.):
    """Newton steps on a convex, regularized conditional likelihood."""
    scale = np.maximum(.2, x.std(axis=1).mean(axis=0))
    z = (x - x.mean(axis=1, keepdims=True)) / scale
    anchor = np.asarray(prior) * scale
    target = teacher * _softmax(x @ policies.specialist().beta["late"])
    target[:, 0] += 1. - teacher
    flat = z.reshape(-1, z.shape[-1])

    def objective(w):
        return (-np.sum(target*np.log(np.maximum(_softmax(z @ w), 1e-250))) / len(z)
                + .5*ridge*np.sum((w-anchor)**2))

    w = anchor.copy()
    for _ in range(16):
        p = _softmax(z @ w)
        m = (p[:, :, None] * z).sum(axis=1)
        g = ((p-target)[:, :, None]*z).sum(axis=1).mean(axis=0) + ridge*(w-anchor)
        h = (flat.T @ (p.reshape(-1, 1)*flat) - m.T@m) / len(z)
        step = np.linalg.solve(h + ridge*np.eye(len(w)), g)
        before, rate = objective(w), 1.
        while rate > 1e-5 and objective(w-rate*step) > before:
            rate *= .5
        w -= rate * step
        if np.linalg.norm(rate * step) < 1e-6:
            break
    return np.clip(w/scale, -50., 50.).round(10).tolist()


def train(home, records, external, parent, recipe, *, legacy=False, pool=None, check_stop=None):
    x, valid = examples(records, external)
    old = policies.config(home, parent, legacy=legacy)
    initial = old["posterior"] or [.88] + [0.] * 24
    prior = .65*np.asarray(initial) + .35*policies.specialist().beta["late"]
    anchored = fit(x[~valid], prior, recipe["ridge"], recipe["teacher"])
    free = fit(x[~valid], np.zeros(25), .00035, recipe["teacher"])
    # Break the link between trajectory features and the true hand while
    # retaining the frozen V12 likelihood and every row's legal alternatives.
    scrambled = x[~valid].copy()
    rng = np.random.default_rng(7461)
    for row in scrambled:
        row[:, 1:] = row[rng.permutation(len(row)), 1:]
    shuffled = fit(scrambled, prior, recipe["ridge"], recipe["teacher"])
    def nll(data, weights):
        if not len(data):
            return None
        return float(-np.log(np.maximum(_softmax(data @ weights)[:, 0], 1e-250)).mean())
    losses = {k: dict(train=nll(x[~valid], v), validation=nll(x[valid], v))
              for k, v in [("parent", initial), ("anchored", anchored), ("free", free),
                           ("shuffle", shuffled)]}
    # The same parent, action set and continuation network for every ablation.
    search = {k: recipe[k] for k in ("guard", "pilot", "bonus", "prior")}
    base = old
    if "phased" in old:
        # Preserve a promoted residual while activating the trainable late-game
        # search, even when the residual was first trained directly on deep.
        base = dict(old, phased=dict(old["phased"], base="late"))
    specs = {"model": dict(base, posterior=anchored),
             "search": dict(base, **search),
             "joint": dict(base, posterior=anchored, **search),
             "free": dict(base, posterior=free),
             "shuffle": dict(base, posterior=shuffled)}
    if recipe["teacher"]:
        specs["no_teacher"] = dict(base, posterior=fit(x[~valid], prior, recipe["ridge"]))
    if recipe["guard"]:
        specs["no_guard"] = dict(specs["joint"], guard=0.)
    result = dict(train=int(sum(~valid)), validation=int(sum(valid)),
                  data_sha=digest(x.tolist()), losses=losses)
    if not legacy:
        phased, result["phased"] = pp_train.fit(old, records, external, deep=parent == "deep",
                                              pool=pool, check_stop=check_stop)
        specs.update(phased)
    result["versions"] = {name: policies.register(home, spec, legacy=legacy)
                          for name, spec in specs.items()}
    return result


def propose(previous, card, base):
    """Mutate a bounded strategy, never the referee, gate, scheduler or its thresholds."""
    focus = card.get("knob") if card else None
    prior_win = previous and previous["selected"]["weighted"]["delta_win"]["mean"]
    net = previous and previous["selected"]["weighted"]["delta_net"]["mean"]
    protect = bool(previous and (prior_win < 0 or net <= 0))
    pilots = [64, 128, 192, 288]
    # Keep the new algorithm distinct even when the winning branch used no pilot.
    used = previous["recipe"]["pilot"] if previous else 0
    start = (pilots.index(used) + 1) % len(pilots) if used else 0
    pilot = next(p for p in pilots[start:]+pilots[:start] if p != base["pilot"])
    return dict(pilot=pilot, ridge=.04 if protect or focus == "guard" else .012,
                teacher=.20 if focus == "distill" else 0.,
                guard=.12 if protect or focus == "guard" else 0.,
                bonus=2.5 if previous and prior_win < 0 else (1. if previous and net <= 0 else 2.),
                prior=1.5 if focus == "search" else 2.,
                focus=focus or "internal", card=card.get("id") if card else None,
                decision=("recover" if protect else "explore") if previous else "initial")
