"""Temporal HyperDou play, PlayNet search at ambiguous actions, and an auction ensemble."""

from benchmarks.doudizhu import hyper, v7, v7_bid
from benchmarks.doudizhu.open_weights import CACHE, DIGESTS
from projects.doudizhu.rules import TRUMPS
from .core import ROOT, check, digest, v9

NAME = "组合D2时序复核"


def artifacts():
    want = DIGESTS["hd-net.pt"]
    check(digest(CACHE / "hd-net.pt") == want, "HyperDou weights changed")
    files = ["benchmarks/doudizhu/" + f + ".py" for f in ("hyper", "v7", "v7_bid", "weights", "open_weights")]
    return {"external/HyperDou-1.0": want, **{f: digest(ROOT / f) for f in files}}


class Fusion(hyper.Actor):
    review = None

    def step(self, local, glob, pos):
        z = super().step(local, glob, pos)
        if self.review is None:
            return z
        v, self.review = self.review, None
        groups = {}
        for j, m in enumerate(v.actions):
            groups.setdefault(hyper.tokens(m)[0], []).append(j)
        tops = sorted(groups, key=lambda i: (-z[i], i))
        if len(tops) < 2 or z[tops[0]] - z[tops[1]] > 1.25:
            return z
        if any(v.actions[j].kind in TRUMPS for j in groups[tops[0]]):
            return z
        i, s, w, n, _, meta = v9()._eval_view(v, True)
        pick = hyper.tokens(v.actions[i])[0]
        top = tops[0]
        if pick == top or v.actions[i].kind in TRUMPS or len(groups[pick]) > 1:
            return z
        adv = min(s[i] - s[j] for j in groups[top])
        dw = min(w[i] - w[j] for j in groups[top])
        dn = min(n[i] - n[j] for j in groups[top])
        # The units of paired rollout advantages differ from the policy logits.
        # Never substitute a suggested wing for a different completion.
        gap = z[top] - z[pick]
        if meta[0] == 2:
            ok = gap <= 1.25 and adv >= 0.065 and dw > -0.08
        elif meta[0] == 1:
            ok = gap <= 0.55 and adv >= 0.085 and dw > -0.015 and dn > -0.08
        else:
            ok = gap <= 0.40 and adv >= 0.9 and dw > 0.025 and dn > 0
        if ok:
            z[pick] = z.max() + 1
            self.reason = "review_" + str(meta[0])
        return z


def auction(v):
    actor = v7_bid.BidActor()
    actor.fields = v7_bid.public_bids(v)
    scores = actor.step(*v7_bid.opening(v), 0)
    h = [float(scores[125 + m.rank]) for m in v.actions]
    i, z, *_ = v9()._eval_view(v, False)
    # Separate bid state. The play model only ever sees the public play history.
    j = max(range(len(h)), key=lambda k: h[k] + 0.75 * max(z[k] - z[i], -5))
    return j, "bid_agree" if i == j else "bid_shift"


class Player:
    def __init__(self):
        hyper.weights()
        v9()
        self.actor = Fusion()

    def __call__(self, v):
        if v.landlord is None:
            return auction(v)
        a = self.actor
        allowed, a.reason = v7.lines(v)
        a.review = v if allowed is None and len(v.actions) > 1 else None
        i = a.choose(v, allowed)
        return i, "forced" if len(v.actions) == 1 else a.reason
