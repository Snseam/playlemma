"""Small same-deal integration run, never a promotion match."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from arena.pp45_match import GOALS, paired, player

SEEDS = range(873000001, 873000033)


def play(seed):
    deep = player("deep")
    result = {}
    for goal in GOALS:
        actor, methods = player(goal), Counter()

        def choose(view):
            index = actor(view)
            methods[actor.last_report.method] += 1
            return index

        games = [dict(seat=g.a_seat, won=g.a_won, net=g.a_net, moves=list(g.moves))
                 for g in paired(seed, choose, deep)]
        result[goal] = dict(games=games, methods=dict(methods))
    return dict(seed=seed, results=result)


def summarize(rows):
    stats = {}
    for goal in GOALS:
        methods = Counter()
        wins, net = [], []
        for seed, row in zip(SEEDS, rows, strict=True):
            pair = row["results"][goal]
            if row["seed"] != seed or [x["seat"] for x in pair["games"]] != [0, 1]:
                raise ValueError("Invalid pairing")
            methods.update(pair["methods"])
            wins.extend(g["won"] for g in pair["games"])
            net.extend(g["net"] for g in pair["games"])
        stats[goal] = dict(games=len(wins), wins=sum(wins), mean_net=fmean(net), methods=dict(methods))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="Create a new file")
    group.add_argument("--rerun", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    path = args.out or HERE / "matches.jsonl"
    if args.out and path.exists():
        ap.error("Output file exists")
    if args.out or args.rerun:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(play, SEEDS))
        if args.out:
            with path.open("x") as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if args.rerun and rows != results:
        raise ValueError("New decisions differ")
    print(json.dumps(summarize(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
