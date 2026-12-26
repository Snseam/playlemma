"""Play the same PP45 deal twice, holding the first seat fixed and swapping players."""
import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "projects" / "pp45")]
from pp45.engine import deal
from pp45.player import View, label

GOALS = ("win", "net", "balanced")
PLAYERS = ("v11", "pure", "strict", "time", "deep", "specialist", "safe", "guard", "pool", "adaptive") + GOALS


def player(name):
    if name in GOALS:
        from engines.pp45 import make_player
        return make_player(name)
    if name == "v11":
        from v11.player import choose
        return choose
    if name == "deep":
        from v12.deep import choose
        return choose
    if name in ("pure", "strict", "time"):
        from v12.player import choose
        return partial(choose, mode=name)
    if name == "specialist":
        from v13.compact import Specialist
        return Specialist()
    from league13.adaptive import League, Adaptive
    if name == "adaptive":
        return Adaptive()
    if name in ("safe", "guard", "pool"):
        return League(name)
    raise ValueError(name)


@dataclass(frozen=True)
class Result:
    a_seat: int
    a_won: bool
    a_net: int
    moves: tuple[str, ...]


def paired(seed, a, b):
    """The referee owns the hidden hands. A player sees only the current public View."""
    for a_seat, actors in enumerate(((a, b), (b, a))):
        state = deal(seed)
        moves = []
        while state.winner is None:
            view = View.from_state(state)
            index = actors[view.seat](view)
            if not 0 <= index < len(view.actions):
                raise ValueError(f"Illegal action index {index} from seat {view.seat}")
            action = view.actions[index]
            who = "A" if view.seat == a_seat else "B"
            moves.append(f"{who} {label(action)}")
            state = state.play(action)
        yield Result(a_seat, state.winner == a_seat, state.scores[a_seat], tuple(moves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", choices=PLAYERS, default="deep")
    parser.add_argument("--b", choices=PLAYERS, default="specialist")
    parser.add_argument("--seed", type=int, default=743000617)
    parser.add_argument("--moves", action="store_true", help="Show each public action")
    args = parser.parse_args()
    print(f"PP45  A = {args.a}  B = {args.b}  种子 {args.seed}")
    games = list(paired(args.seed, player(args.a), player(args.b)))
    for g in games:
        print(f"A 坐 {g.a_seat}  先出完的是 {'A' if g.a_won else 'B'}  A 净分 {g.a_net:+d}")
        if args.moves:
            print(" → ".join(g.moves))
    print(f"A 先出完 {sum(g.a_won for g in games)}/2 局，场均净分 {sum(g.a_net for g in games) / 2:+.2f}")


if __name__ == "__main__":
    main()
