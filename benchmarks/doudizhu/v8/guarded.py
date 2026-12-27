"""V8.1 leaves trump and rocket timing to the base network and its public tactical checks."""
from benchmarks.doudizhu import hyper
from benchmarks.doudizhu.v8 import policy
from projects.doudizhu.rules import TRUMPS


def review(scores, v):
    head = max((hyper.tokens(m)[0] for m in v.actions), key=lambda j: (scores[j], -j))
    if any(m.kind in TRUMPS and hyper.tokens(m)[0] == head for m in v.actions):
        return None
    pick = policy.proposal(scores, v)
    if pick is not None and any(m.kind in TRUMPS and hyper.tokens(m)[0] == pick for m in v.actions):
        return None
    return pick


class Guarded(hyper.Actor):
    def step(self, local, glob, pos):
        scores = super().step(local, glob, pos)
        if self.review is not None:
            v, self.review = self.review, None
            pick = review(scores, v)
            if pick is not None:
                scores[pick] = scores.max() + 1
                self.changed = True
        return scores


class Policy(policy.Policy):
    def __init__(self):
        self.actor = Guarded()
