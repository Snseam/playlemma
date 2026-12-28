"""Monte Carlo successor features for PP45. Public scoring, offline outcome labels."""
from dataclasses import dataclass

import numpy as np

from research.pp45.adapt import choose, inputs, situation
from research.pp45.anchored import WIDTH, log_policy, sample
from research.pp45.rule_player import _routes
from research.pp45.transfer import candidates
from research.pp45.unseen import Rule, shutout
from pp45.player import View

SOURCE = Rule(10, 15)
MIX = .5
TV = .10
SCALE = np.array([8., 1., 1.])
CONFIG = dict(seed=187114, width=64, epochs=40, batch=256, rate=.003)


def outcomes(end, seat):
    """Signed remaining cards, secured bomb difference, shutout sign, actual win."""
    sign = 1 - 2*seat
    return np.array([sign * (len(end.hands[1])-len(end.hands[0])),
                     sign * (end.bombs[0]-end.bombs[1]), sign * shutout(end),
                     int(end.winner == seat)], dtype=float)


def examples(state, head):
    """All candidates share a deal. Both seats use the fixed source policy afterwards."""
    pending = []
    while state.winner is None:
        v = View.from_state(state)
        pick = choose(v, SOURCE.bomb, head)
        if not situation(v):
            ids = candidates(v)
            if len(ids) > 1:
                # First row describes the E7 choice relative to itself.
                x = inputs(v, (ids[0], *ids), True)
                pending.append((state, x, ids, pick))
        state = state.play(v.actions[pick])
    for before, x, ids, pick in pending:
        y = []
        for i in ids:
            end = state if i == pick else before.play(before.actions()[i])
            while end.winner is None:
                v = View.from_state(end)
                end = end.play(v.actions[choose(v, SOURCE.bomb, head)])
            y.append(outcomes(end, before.turn))
        y = np.stack(y)
        y[:, :3] -= y[0, :3].copy()
        yield x, y


def prepare(x):
    full = (x[:, :2] == 1).astype(float)
    return np.column_stack((x, full, full.prod(axis=1)))


def predict_raw(x, params):
    u, c, w, bias = params
    h = np.tanh(x @ u + c)
    out = h @ w + bias
    out[:, 2] *= x[:, -3:-1].any(axis=1)  # Neither side can be shut out once both have played.
    out[:, 3] = 1/(1+np.exp(-np.clip(out[:, 3], -40., 40.)))
    return h, out


def gradients(x, y, params):
    h, pred = predict_raw(x, params)
    # Half squared errors for normalized advantage components, BCE for win probability.
    d = (pred-y) / len(y)
    d[:, 2] *= x[:, -3:-1].any(axis=1)
    back = (d @ params[2].T) * (1-h*h)
    return x.T @ back, back.sum(axis=0), h.T @ d, d.sum(axis=0)


def fit(x, y, *, seed, width, epochs, batch, rate):
    rng = np.random.default_rng(seed)
    x = prepare(x)
    y = y / np.r_[SCALE, 1.]
    params = (rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], width)), np.zeros(width),
              rng.normal(0, .04, (width, 4)), np.zeros(4))
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start+batch]
            step += 1
            grad = gradients(x[idx], y[idx], params)
            for p, a, b, g in zip(params, m, v, grad, strict=True):
                a[:] = .9*a + .1*g
                b[:] = .999*b + .001*g*g
                p -= rate*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError("Nonfinite successor network")
    return params


def predict(x, params):
    _, y = predict_raw(prepare(x), params)
    y[:, :3] *= SCALE
    return y


def price(rule):
    return np.array([1., rule.bomb, rule.extra])


def representation(x, head):
    """Match the 140-feature public residual basis of the previous experiment."""
    h = np.tanh(x[:, :33] @ head.hidden + head.bias)
    delta = np.column_stack((x[:, 20:33]-x[:, 7:20], x[:, 33:]))
    contexts = (x[:, 1] == 1, x[:, 3], x[:, 4])
    return np.column_stack((h, delta, *(delta*c[:, None] for c in contexts)))


def value(x, params, head, shift, rule, mix=MIX):
    phi = representation(x, head)
    sf = predict(x, params)[:, :3]
    prior = head.gains(x[:, :33]) + phi @ shift
    return (1-mix)*prior + mix*(sf @ price(rule)), phi, sf


def changed(source, target):
    if source.argmax() != target.argmax():
        return True
    return np.abs(np.exp(log_policy(source))-np.exp(log_policy(target))).sum() >= 2*TV


@dataclass
class Actor:
    rule: Rule
    params: tuple
    head: object
    original: object
    shift: np.ndarray
    correction: np.ndarray
    focus: bool = False
    mix: float = MIX

    @property
    def bonus(self):
        return self.rule.bomb

    def act(self, v, rng=None, record=None):
        if situation(v):
            return _routes(v).evaluate(self.bonus)[0]
        ids = candidates(v)
        if len(ids) == 1:
            return ids[0]
        x = inputs(v, ids, True)
        gains, phi, sf = value(x, self.params, self.head, self.shift, self.rule, self.mix)
        logits = np.r_[0., gains]
        selected = sample(np.r_[0., gains + phi @ self.correction], rng)
        if record is not None:
            keep = True
            if self.focus:
                before = (1-self.mix)*self.original.gains(x[:, :33]) + self.mix*(sf @ price(SOURCE))
                keep = changed(np.r_[0., before], logits)
            if keep:
                record.append((ids, logits, np.vstack((np.zeros(WIDTH), phi)), selected))
        return ids[selected]

    def __call__(self, v):
        return self.act(v)
