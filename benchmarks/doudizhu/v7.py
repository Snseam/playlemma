"""V7: one isolated temporal policy per seat plus verified, public tactical constraints."""
from benchmarks.doudizhu.hyper import Actor
from engines.doudizhu import proof, player
from projects.doudizhu.rules import TRUMPS, plays, remove


def lines(v, cropped=False):
    """Lock a last multiplier, take a win, or retain all publicly certified wins."""
    for i, m in enumerate(v.actions):
        if (m.kind in TRUMPS and len(m.cards) < len(v.hand) and player._locked(v, m)):
            rest = remove(v.hand, m.cards)
            if any(len(a.cards) == len(rest) for a in plays(rest)):
                return (i,), "locked_multiplier"
    for i, m in enumerate(v.actions):
        if len(m.cards) == len(v.hand):
            return (i,), "finish"
    # proof.solve requires the complete ordered list of DDZ54 legal actions.
    cert = None if cropped else proof.try_solve(v)
    if cert and cert.winners:
        return cert.winners, "proof"
    return None, "network"


class Policy:
    def __init__(self):
        self.actor = Actor()

    def choose(self, v, cropped=False):
        allowed, self.reason = lines(v, cropped)
        return self.actor.choose(v, allowed)
