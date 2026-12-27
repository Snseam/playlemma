"""Independent small-tree audit of the two public-information solvers.

Run as a module to reproduce the certificate sample from fresh V2 deals.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from engines.guandan.endgame import solve, security
from engines.guandan.policy import choose
from projects.guandan.cards import DECK, show
from projects.guandan.game import deal

HERE = Path(__file__).resolve().parent
START = 84570001
DEALS = 130


def enumerate_worlds(state):
    """Materialize each allocation without reading the referee's hidden split."""
    obs = state.observe()
    unknown = list(DECK)
    for c in obs.hand:
        unknown.remove(c)
    for _, action in obs.history:
        for c in action.cards:
            unknown.remove(c)
    active = [s for s, n in enumerate(obs.counts) if s != obs.seat and n]
    hands = [()] * 4
    hands[obs.seat] = obs.hand
    for cards in sorted(set(combinations(sorted(unknown), obs.counts[active[0]]))):
        rest = list(unknown)
        for c in cards:
            rest.remove(c)
        hands[active[0]] = cards
        if len(active) == 2:
            hands[active[1]] = tuple(sorted(rest))
        yield replace(state, hands=tuple(hands), history=())


def reference(state):
    """Minimize over feasible PUBLIC moves, grouping all compatible deals.

    The maximizing player must choose a single continuation for the entire
    information set. No perfect-information maximization within each deal.
    """
    seat = state.turn
    initial = tuple(enumerate_worlds(state))

    @cache
    def value(worlds):
        first = worlds[0]
        if first.turn is None:
            return first.scores[seat]
        if seat in first.order:
            return 4 - first.order.index(seat)
        groups = defaultdict(list)
        for world in worlds:
            for i, m in enumerate(world.actions()):
                groups[m].append(replace(world.play(i), history=()))
        if first.turn == seat:
            if not all(len(g) == len(worlds) for g in groups.values()):
                raise AssertionError("strategy depends on a private assignment")
            return max(value(tuple(branch)) for branch in groups.values())
        return min(value(tuple(branch)) for branch in groups.values())

    values = tuple(value(tuple(replace(s.play(i), history=()) for s in initial))
                   for i in range(len(state.actions())))
    value.cache_clear()
    return values, len(initial)


def audit():
    summary = Counter()
    examples = {}
    for seed in range(START, START + DEALS):
        game = deal(seed, 2 + (seed-START) % 13)
        while game.turn is not None:
            obs = game.observe()
            policy = choose(obs)
            if len(obs.moves) >= 2 and sum(obs.counts) <= 8 and obs.order:
                cert = solve(obs) if len(obs.order) == 2 else security(obs)
                if cert and cert.nodes:
                    kind = "duel" if len(obs.order) == 2 else "hidden"
                    if kind == "hidden" and sum(obs.counts) > 7:
                        game = game.play(policy)
                        continue
                    values, n = reference(game)
                    if values != cert.values:
                        raise AssertionError((seed, len(obs.history), values, cert.values))
                    summary[kind + "_positions"] += 1
                    summary[kind + "_actions"] += len(values)
                    summary[kind + "_allocations"] += n
                    if policy not in cert.best:
                        summary[kind + "_v2_regrets"] += 1
                        if kind not in examples or n > examples[kind]["allocations"]:
                            examples[kind] = dict(seed=seed, level=obs.level, step=len(obs.history)+1,
                                seat=obs.seat, counts=obs.counts, order=obs.order, allocations=n,
                                hand=show(obs.hand), target=obs.target and obs.target.label(),
                                options=[m.label()+" "+" ".join(show(m.cards)) for m in obs.moves],
                                v2=policy, values=values)
            game = game.play(policy)
    return dict(start=START, deals=DEALS, summary=dict(summary), examples=examples)


if __name__ == "__main__":
    result = json.dumps(audit(), indent=2, ensure_ascii=False) + "\n"
    path = HERE / "certificates.json"
    if path.exists():
        if result != path.read_text():
            raise ValueError("saved certificate sample differs")
    else:
        path.write_text(result)
    print(result)
