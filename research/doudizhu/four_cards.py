"""A pure saddle point for every <=4 card game and some larger continuations."""
from fractions import Fraction

from research.doudizhu.net_equilibrium import NetGame


def singleton_plan(team):
    """The entire side has one card per member. Finish whenever legally possible."""
    plan = []
    for v in team:
        if len(v.hand) != 1:
            raise ValueError("expected a side of singleton hands")
        plan.append(next(i for i,m in enumerate(v.actions) if m.cards))
    return tuple(plan)


def eligible(public):
    """Every player holds 1..3 cards and one complete side consists of singletons."""
    return (min(public.counts) >= 1 and max(public.counts) <= 3 and
            (public.counts[public.landlord] == 1 or
             all(n == 1 for s,n in enumerate(public.counts) if s != public.landlord)))


def solve(public, game=None):
    """Fix a weakly dominant side and take just one full best response.

    A rocket either ends the game or forces two passes and then a one-card
    finish. Only the opposing side can play it. Neither type of spring can
    become newly available to the singleton side here.
    """
    if not eligible(public):
        raise ValueError("requires a singleton side and at most three cards per seat")
    if game is None:
        game = NetGame(public)
    fixed = int(public.counts[public.landlord] > 1)
    plans = [None,None]
    plans[fixed] = {singleton_plan(game.decisions[fixed]):Fraction(1)}
    best, action = game.response(1-fixed,plans[fixed])
    plans[1-fixed] = {action:Fraction(1)}
    value = game.points(Fraction(best if fixed else game.mass-best, game.mass))
    return value,tuple(plans)
