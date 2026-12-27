"""PP45 self-play improvement. No change to the original policy or rule generator."""
from functools import lru_cache

import numpy as np

from research.pp45.rule_player import _routes
from research.pp45.transfer import Adapter, Model, candidates, features, loss_grad
from pp45.engine import plays, remove
from pp45.player import View

BASE = 33
EXTRA = 14


@lru_cache(maxsize=32768)
def one_lead(hand):
    """A shape feature, not a prediction that we will get the lead back."""
    return bool(hand) and any(m.cards == hand for m in plays(hand))


@lru_cache(maxsize=32768)
def two_leads(hand):
    return (len(hand) <= 10 and not one_lead(hand)
            and any(one_lead(remove(hand, m.cards)) for m in plays(hand)))


def signals(v, action):
    """Public shape and tempo features. The same vector is used by all augmented arms."""
    m = v.actions[action]
    rest = remove(v.hand, m.cards)
    singles = [r for r in rest if rest.count(r) == 1]
    return np.array([
        one_lead(rest), two_leads(rest), len(rest) <= 10,
        sum(r <= 9 for r in singles) / 7, any(r >= 14 for r in rest),
        any(rest.count(r) >= 3 for r in rest),
        bool(rest) and len(set(rest)) == 1, len(rest) == 1,
        len(m.cards) > v.opp_n, v.opp_n <= 2, v.opp_n <= 5,
        m.kind == "bomb" and one_lead(rest),
        m.kind == "four", m.kind in ("straight", "pairs", "plane")
    ], dtype=np.float64)


def inputs(v, ids, expanded):
    x = features(v, ids)
    if not expanded:
        return x
    first = signals(v, ids[0])
    differences = np.stack([signals(v, i) - first for i in ids[1:]])
    return np.column_stack((x, differences))


def initial(models, kind, bonus, seed):
    """Materialize a fresh trainable copy. Extra input rows begin at zero."""
    if kind not in ("scratch", "old", "zero", "tuned", "plain", "direct"):
        raise ValueError(kind)
    model = models["direct" if kind == "direct" else "hyper"]
    head = model.bind(10 if kind == "old" else bonus)
    if kind == "scratch":
        rng = np.random.default_rng(seed)
        width = len(head.output)
        # Random representation with a neutral initial decision (E7 tie break).
        u = rng.normal(0, 1 / np.sqrt(BASE + EXTRA), (BASE + EXTRA, width))
        return Adapter(u, np.zeros(width), np.zeros(width))
    extra = 0 if kind in ("zero", "plain") else EXTRA
    return Adapter(np.pad(head.hidden, ((0, extra), (0, 0))),
                   head.bias.copy(), head.output.copy())


def situation(v):
    return v.opp_n == 1 and len(v.hand) <= 8


def choose(v, bonus, head):
    if situation(v):
        return _routes(v).evaluate(bonus)[0]
    ids = candidates(v)
    if len(ids) == 1:
        return ids[0]
    return ids[head.select(inputs(v, ids, len(head.hidden) > BASE))]


def episode(state, bonus, head, scores):
    """Play both seats with the current snapshot. Branch once per alternative.

    Only the offline simulator sees both hands. The actual continuation supplies
    one label for free. Each other action is played to the end with the same
    snapshot on the very same deal, including exact play in eligible endings.
    """
    decisions = []
    while state.winner is None:
        v = View.from_state(state)
        ids = () if situation(v) else candidates(v)
        if not ids:
            i = _routes(v).evaluate(bonus)[0]
        elif len(ids) == 1:
            i = ids[0]
        else:
            x = inputs(v, ids, len(head.hidden) > BASE)
            pick = head.select(x)
            i = ids[pick]
            decisions.append((state, ids, pick, x))
        state = state.play(v.actions[i])
    terminal = scores(state, bonus)
    for start, ids, pick, x in decisions:
        returns = []
        for j, action in enumerate(ids):
            if j == pick:
                returns.append(terminal[start.turn])
                continue
            s = start.play(start.actions()[action])
            while s.winner is None:
                v = View.from_state(s)
                s = s.play(v.actions[choose(v, bonus, head)])
            returns.append(scores(s, bonus)[start.turn])
        yield x, (np.asarray(returns[1:]) - returns[0]) / 10.


def update(head, x, y, seed, *, rate, epochs, batch):
    """Fit paired net gains with Adam, restarting moments at each checkpoint."""
    params = [p.copy() for p in (head.hidden, head.bias, head.output)]
    model = Model("hyper", *params, np.zeros_like(head.output))
    rng = np.random.default_rng(seed)
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for _ in range(epochs):
        shuffle = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            idx = shuffle[start:start + batch]
            # z=0 because the rule has already been bound. No cross-rule updates.
            _, grads = loss_grad(model, x[idx], np.zeros(len(idx)), y[idx])
            step += 1
            for p, g, m, v in zip(params, grads[:3], first, second, strict=True):
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                p -= rate * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
    if not step or not all(np.isfinite(p).all() for p in params):
        raise ValueError("Empty or unstable update")
    return Adapter(*params), step
