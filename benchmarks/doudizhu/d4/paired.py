"""Duplicate fixed-contract DDZ54 benchmark. One actor per seat and game."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import mean, stdev

from engines.doudizhu import endplay
from projects.doudizhu import rules

from . import core

PAIRS = (("d4", "v9"), ("d4", "v81"), ("v81", "v9"), ("v9", "v41"))


def actor(name):
    if name == "v81":
        from benchmarks.doudizhu.v8.guarded import Policy

        return Policy().choose
    if name == "d4":
        from .d4 import Player

        player = Player()
        return lambda v: player(v)[0]
    if name == "v9":
        return core.v9().choose
    if name == "v41":
        return endplay.choose
    raise ValueError(name)


def play(state, first, second, side):
    if state.landlord is None:
        return 0.5, 0
    players = [actor(first if int(i != state.landlord) == side else second) for i in range(3)]
    while state.turn is not None:
        view = state.actor()
        index = players[view.seat](view)
        core.check(type(index) is int and 0 <= index < len(view.actions), "invalid move")
        state = state.step(index)
    net = rules.settle(state)["scores"][state.landlord] * (1 - 2 * side)
    return int(net > 0), net


def deal(seed):
    state = rules.deal(seed)
    while state.turn is not None and state.landlord is None:
        state = state.step(endplay.choose(state.actor()))
    return [[play(state, a, b, seat) for seat in (0, 1)] for a, b in PAIRS]


def interval(values):
    # Two-sided 98.75%, df=511. A deal is the independent unit.
    center = mean(values)
    margin = 2.5065804498532467 * stdev(values) / len(values) ** 0.5
    return [center, center - margin, center + margin]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    deal(732292000)  # Compile before forking.
    with ProcessPoolExecutor(args.workers) as pool:
        data = list(pool.map(deal, range(732292000, 732292512)))
    for (a, b), pairs in zip(PAIRS, zip(*data)):
        win, net = [interval([mean(game[i] for game in pair) for pair in pairs]) for i in (0, 1)]
        print(json.dumps(dict(pair=[a, b], win=win, net=net, passed=win[1] > 0.5 and net[1] > 0)))


if __name__ == "__main__":
    main()
