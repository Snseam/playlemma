"""V8 public re-ranking. Consult an independent win-oriented head on uncertain moves."""
import numpy as np

from benchmarks.doudizhu import fpdou, hyper, v7


def proposal(logits, v):
    """Only compare complete one-token choices. Never give an unfinished move an oracle kicker."""
    words = [hyper.tokens(move) for move in v.actions]
    head = max({w[0] for w in words}, key=lambda j: (logits[j], -j))
    singles = {w[0]: i for i, w in enumerate(words) if len(w) == 1}
    if head not in singles:
        return None
    # The tolerance is in HyperDou's policy logits, not win-probability units.
    legal = [j for j in singles if logits[head]-logits[j] <= 2]
    if len(legal) < 2:
        return None
    role, x = fpdou.inputs(v)
    scores = fpdou.logits(role, x[[singles[j] for j in legal]])
    probs = hyper.softmax(scores)
    win = probs[:, 4:].sum(axis=1)
    net = probs @ fpdou.weights(role)[-1]
    current = legal.index(head)
    # A larger discrepancy needs more win-rate evidence. Limit predicted score sacrifices.
    better = [(win[k]-win[current] - .025*(logits[head]-logits[j]), -j)
              for k, j in enumerate(legal) if net[k] >= net[current]-.18]
    gain, negative = max(better)
    return -negative if gain > .035 else None


class Advisor(hyper.Actor):
    def step(self, local, glob, pos):
        scores = super().step(local, glob, pos)
        if self.review is not None:
            v, self.review = self.review, None
            j = proposal(scores, v)
            if j is not None:
                scores[j] = scores.max() + 1
                self.changed = True
        return scores


class Policy(v7.Policy):
    def __init__(self):
        self.actor = Advisor()

    def choose(self, v, cropped=False):
        allowed, self.reason = v7.lines(v, cropped)
        self.actor.review = v if allowed is None and 1 < len(v.actions) <= 32 else None
        self.actor.changed = False
        index = self.actor.choose(v, allowed)
        if self.actor.changed:
            self.actor.overridden = True
            self.reason = "win_advisor"
        return index
