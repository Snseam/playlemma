"""Expected policy gradient on PP45 self-play decisions with a fixed KL reference."""
from dataclasses import dataclass
from random import Random

import numpy as np

from research.pp45.adapt import inputs, situation
from research.pp45.rule_player import _routes
from research.pp45.transfer import Adapter, candidates, check_bonus
from pp45.player import View

WIDTH = 140


def encoding(v, head, ids):
    """Same public basis as pp45_adapt.calibrate.design. First action is E7."""
    x = inputs(v, ids, True)
    h = np.tanh(x[:, :33] @ head.hidden + head.bias)
    diff = np.column_stack((x[:, 20:33] - x[:, 7:20], x[:, 33:]))
    contexts = (x[:, 1] == 1, x[:, 3], x[:, 4])
    phi = np.column_stack((h, diff, *(diff * c[:, None] for c in contexts)))
    return np.r_[0., 10 * (h @ head.output)], np.vstack((np.zeros(WIDTH), phi))


def log_policy(logits):
    normalized = logits - np.max(logits, axis=-1, keepdims=True)
    return normalized - np.log(np.exp(normalized).sum(axis=-1, keepdims=True))


def objective(w, batch, beta):
    """One-step improvement surrogate. Returns are held fixed inside each update."""
    ref_log, features, rewards = batch
    logp = log_policy(ref_log + features @ w)
    p = np.exp(logp)
    ratio = logp - ref_log
    adjusted = rewards - beta * ratio
    values = (p * adjusted).sum(axis=1, keepdims=True)
    # The extra -beta constant in d(-beta KL)/dp cancels under centering.
    coeff = p * (adjusted - values)
    grad = coeff.reshape(-1) @ features.reshape(-1, len(w)) / len(values)
    return float(values.mean()), grad, float((p * ratio).sum(axis=1).mean())


def pack(examples):
    n, m = len(examples), max(len(x[0]) for x in examples)
    logits = np.full((n, m), -1e9)
    x = np.zeros((n, m, WIDTH))
    rewards = np.zeros((n, m))
    for i, (base, phi, returns) in enumerate(examples):
        stop = len(base)
        logits[i, :stop] = base
        x[i, :stop] = phi
        rewards[i, :stop] = returns
    return log_policy(logits), x, rewards


def improve(w, batch, beta, *, rate, steps):
    """Full batch Adam ascent. New rollout data and reset moments each round."""
    if beta < 0 or steps < 1 or rate <= 0:
        raise ValueError("Invalid policy optimizer configuration")
    current = w.copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    for i in range(1, steps + 1):
        _, grad, _ = objective(current, batch, beta)
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad ** 2
        current += rate * (first / (1 - .9 ** i)) / (np.sqrt(second / (1 - .999 ** i)) + 1e-8)
    if not np.isfinite(current).all():
        raise ValueError("Nonfinite policy")
    return current


def sample(logits, rng):
    if rng is None:
        return int(logits.argmax())
    # An injected per-episode RNG makes training independent of process scheduling.
    return rng.choices(range(len(logits)), weights=np.exp(logits - logits.max()), k=1)[0]


@dataclass(frozen=True, eq=False)
class Policy:
    bonus: int
    head: Adapter
    weights: np.ndarray

    def __post_init__(self):
        check_bonus(self.bonus)
        w = np.array(self.weights, dtype=float, copy=True)
        if w.shape != (WIDTH,) or not np.isfinite(w).all():
            raise ValueError("Bad policy parameters")
        w.flags.writeable = False
        object.__setattr__(self, "weights", w)

    def act(self, v, rng=None, record=None):
        if situation(v):
            return _routes(v).evaluate(self.bonus)[0]
        ids = candidates(v)
        if len(ids) == 1:
            return ids[0]
        base, phi = encoding(v, self.head, ids)
        chosen = sample(base + phi @ self.weights, rng)
        if record is not None:
            record.append((ids, base, phi, chosen))
        return ids[chosen]

    def __call__(self, v):
        return self.act(v)


def rollouts(initial, policy, rng_seed, scores):
    """Sample one current-policy trajectory; enumerate candidate actions on it.

    The played branch reuses its terminal reward. Other branches each get one
    sampled continuation under the same fixed policy for both players.
    """
    rng = Random(rng_seed)
    branch = Random(rng_seed ^ 0x53C7129)
    state = initial
    steps = []
    while state.winner is None:
        view = View.from_state(state)
        record = []
        i = policy.act(view, rng, record)
        if record:
            steps.append((state, *record[0]))
        state = state.play(view.actions[i])
    final = scores(state, policy.bonus)
    for start, ids, base, phi, chosen in steps:
        returns = []
        for j, i in enumerate(ids):
            if j == chosen:
                returns.append(final[start.turn])
                continue
            s = start.play(start.actions()[i])
            while s.winner is None:
                v = View.from_state(s)
                s = s.play(v.actions[policy.act(v, branch)])
            returns.append(scores(s, policy.bonus)[start.turn])
        yield base, phi, np.asarray(returns, dtype=float)
