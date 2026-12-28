"""Offline PP45 settlement variants. Same legal actions, public information and deck."""
from dataclasses import dataclass

import numpy as np

from research.pp45.anchored import WIDTH, Policy, pack, rollouts
from research.pp45.transfer import check_bonus


@dataclass(frozen=True)
class Rule:
    bomb: int
    extra: int  # additional points for all 15 cards left

    def __post_init__(self):
        check_bonus(self.bomb)
        if type(self.extra) is not int or not 0 <= self.extra <= 30:
            raise ValueError("Expected shutout premium in 0..30")

    @property
    def key(self):
        return f"b{self.bomb}_s{self.extra}"

    def scores(self, end, bonus):
        if bonus != self.bomb:
            raise ValueError("Wrong settlement for policy")
        base = end.scores[0]
        net = (base + (self.bomb - 10) * (end.bombs[0] - end.bombs[1])
               + (self.extra - 15) * shutout(end))
        return net, -net


def shutout(end):
    if end.winner is None:
        raise ValueError("Cannot settle a live game")
    return int(len(end.hands[1]) == 15) - int(len(end.hands[0]) == 15)


def event_scores(end, bonus):
    """episode() divides by ten. Return only the signed source-rule event label."""
    if bonus != 10:
        raise ValueError("Event supervision is restricted to the source rule")
    label = 10 * shutout(end)
    return label, -label


def offset(rule, event):
    """Revalue the predicted change in signed shutout frequency vs E7's move."""
    return (rule.extra - 15) * np.asarray(event, dtype=float)


def collect(deals, rule, head, shift, correction):
    """Sample around the revalued policy. Its logits also define the frozen KL anchor."""
    policy = Policy(rule.bomb, head, shift + correction)
    examples = []
    for seed, state in deals:
        for base, phi, rewards in rollouts(state, policy, seed * 1000003 + 7463, rule.scores):
            examples.append((base + phi @ shift, phi, rewards))
    return pack(examples), sum(len(x[0]) - 1 for x in examples)
