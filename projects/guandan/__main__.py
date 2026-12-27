"""A local, reproducible multi-deal demonstration of promotion and tribute."""
import argparse

from adapters.guandan import choose, result, view
from projects.guandan.cards import RANKS, show
from projects.guandan.game import deal, next_deal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=873000001)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--level", type=int, choices=range(2, 15), default=2)
    parser.add_argument("--moves", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    state = deal(args.seed, args.level)
    for n in range(args.rounds):
        if n:
            state = next_deal(state, args.seed + n)
        print(f"第{n+1}副 · 种子 {args.seed+n} · 甲队 V2 {RANKS[state.levels[0]]}级 · "
              f"乙队 V1 {RANKS[state.levels[1]]}级 · {state.turn+1}号先出")
        print(view(state, state.turn)["prompt"])
        while state.turn is not None:
            profile = "fast" if state.turn % 2 else "standard"
            index = choose(state, profile)
            if args.moves:
                move = state.actions()[index]
                print(f"  {state.turn+1}号  {move.label()}  {' '.join(show(move.cards))}")
            state = state.play(index)
        print(result(state)["summary"])
        if state.passed_ace:
            break


if __name__ == "__main__":
    main()
