"""Draw an equilibrium plan once per team; act with one local observation at a time."""
from math import lcm
from secrets import randbelow

from research.doudizhu.coalition import Game, Public


def draw(dist, random_below=randbelow):
    """Sample a pure plan exactly from a rational distribution, independently of the deal."""
    scale = lcm(*(p.denominator for p in dist.values()))
    ticket = random_below(scale)
    for plan, p in dist.items():
        ticket -= int(p * scale)
        if ticket < 0:
            return plan
    raise ValueError("invalid mixture")


def local_action(view, decisions, plan):
    """Only the actor's own View enters the policy. None if human play left the solved tree."""
    for i, move in enumerate(view.actions):
        if len(move.cards) == len(view.hand):
            return i
    if len(view.actions) == 1:
        return 0
    index = decisions.get(view)
    return None if index is None else plan[index]


class Continuation:
    """One public solve, independent team draws, no updates from other seats' private views."""

    def __init__(self):
        self.plans = None
        self.value = None
        self.stopped = False

    def observe(self, public: Public):
        if self.plans is not None or self.stopped or sum(public.counts) not in (5, 6):
            return
        game = Game(public)
        if not all(game.decisions):
            return
        try:
            self.value, strategies, _ = game.solve()
        except OverflowError:
            self.stopped = True
            return
        self.plans = tuple((decisions, draw(dist)) for decisions, dist in zip(game.decisions, strategies))

    def choose(self, view):
        if self.plans is not None:
            return local_action(view, *self.plans[int(view.seat != view.landlord)])
        return None
