"""Isolated, deterministic deal blocks. Each row is the unit for inference."""
import argparse
import concurrent.futures
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FILES = {
    "guandan": ["projects/guandan/cards.py", "projects/guandan/game.py",
                *("engines/guandan/"+name for name in ("policy.py", "search.py", "structure.py",
                    "rerank.py", "tempo.py", "endgame.py", "v3.json"))],
    "doudizhu": ["projects/doudizhu/rules.py", *("engines/doudizhu/"+name for name in
                    ("player.py", "compact.py", "compact.json", "endplay.py", "worlds.py", "proof.py"))],
}
SERIES = {"guandan": ("V5-V2", "V5-V4"), "doudizhu": ("V4.1", "V4", "V2")}


def fingerprint(game):
    names = FILES[game] + ["deploy/experiments/arena.py"]
    return {k: sha256((ROOT/k).read_bytes()).hexdigest() for k in names}


def play(game, seed, arm, side, level, replay=None):
    if game == "guandan":
        from projects.guandan.game import deal
        from engines.guandan import policy, structure, tempo
        state = deal(seed, level)
        opponent = policy.choose if arm == "V5-V2" else structure.choose
    else:
        from projects.doudizhu import rules
        from engines.doudizhu import player, compact, endplay
        state = rules.deal(seed)
    moves = []
    while state.turn is not None:
        if replay is not None:
            move = replay[len(moves)]
        elif game == "guandan":
            view = state.observe()
            move = (tempo.choose if view.seat % 2 == side else opponent)(view)
        else:
            view = state.actor()
            if view.seat != side:
                move = player.choose(view, "guard")
            elif arm == "V4.1":
                move = endplay.choose(view)
            elif arm == "V4":
                move = compact.choose(view)
            else:
                move = player.choose(view, "v2")
        moves.append(move)
        state = state.play(move) if game == "guandan" else state.step(move)
    scores = state.scores if game == "guandan" else rules.settle(state)["scores"]
    if sum(scores) or (replay is not None and replay != moves):
        raise ValueError("Score or trace mismatch")
    return [scores[side], moves]


def block(job, replay=None):
    game, seed, level = job
    series = {}
    for arm in SERIES[game]:
        series[arm] = [play(game, seed, arm, side, level, None if replay is None else replay[arm][side][1])
                       for side in range(2 if game == "guandan" else 3)]
    return [seed, level, series]


def jobs(game, start, count):
    return [(game, start+i, 2 + i%13 if game == "guandan" else None) for i in range(count)]


def run(game, start, count, workers, folder):
    plan = jobs(game, start, count)
    start_time = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        with gzip.open(folder/"games.jsonl.gz", "xt", compresslevel=2) as log:
            for i, row in enumerate(pool.map(block, plan, chunksize=2)):
                log.write(json.dumps(row, separators=(",", ":"))+"\n")
                if (i+1) % 128 == 0:
                    print(i+1, "deals", round(time.monotonic()-start_time, 2), flush=True)
    meta = dict(game=game, start=start, count=count, workers=workers, python=sys.version.split()[0],
                seconds=round(time.monotonic()-start_time, 4), sources=fingerprint(game),
                sha256=sha256((folder/"games.jsonl.gz").read_bytes()).hexdigest())
    (folder/"receipt.json").write_text(json.dumps(meta, indent=2))
    print("complete", count, meta["seconds"], meta["sha256"], flush=True)


def interval(xs):
    mean = fmean(xs)
    width = 1.96 * stdev(xs)/math.sqrt(len(xs))
    return dict(mean=mean, ci95=[mean-width, mean+width])


def summarize(game, rows):
    output = {}
    for arm in SERIES[game]:
        scores = [[s for s, _ in row[2][arm]] for row in rows]
        wins = [fmean(1 if s > 0 else 0 if s < 0 else .5 for s in side) for side in scores]
        points = [fmean(side) for side in scores]
        output[arm] = dict(win=interval(wins), net=interval(points))
        if game == "doudizhu":
            if arm == "V4.1":
                reference = wins, points
                continue
            output[f"V4.1-{arm}"] = dict(
                win=interval([x-y for x, y in zip(reference[0], wins)]),
                net=interval([x-y for x, y in zip(reference[1], points)]),
                changed_games=sum(a != b for row in rows for a, b in zip(row[2]["V4.1"], row[2][arm])))
    return output


def verify(game, start, count, folder, stride=128):
    meta = json.loads((folder/"receipt.json").read_bytes())
    if (meta["game"], meta["start"], meta["count"]) != (game, start, count) or meta["sources"] != fingerprint(game):
        raise ValueError("Experiment identity changed")
    if meta["sha256"] != sha256((folder/"games.jsonl.gz").read_bytes()).hexdigest():
        raise ValueError("Result digest mismatch")
    with gzip.open(folder/"games.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    checked = 0
    for i, (job, row) in enumerate(zip(jobs(game, start, count), rows, strict=True)):
        if i % stride == 0 or i == count-1:
            if block(job) != row:
                raise ValueError(f"Policy replay mismatch {job}")
            checked += 1
        elif block(job, row[2]) != row:
            raise ValueError(f"Referee replay mismatch {job}")
    games_per_deal = 4 if game == "guandan" else 9
    return dict(meta, games=count*games_per_deal, replayed=count*games_per_deal,
                policy_recomputed=checked*games_per_deal, metrics=summarize(game, rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation", choices=["run", "verify"])
    ap.add_argument("game", choices=FILES)
    ap.add_argument("start", type=int)
    ap.add_argument("count", type=int)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if not (2 <= args.count <= 10000 and 1 <= args.workers <= 64):
        ap.error("invalid deal or worker count")
    if args.operation == "run":
        run(args.game, args.start, args.count, args.workers, args.folder)
    else:
        print(json.dumps(verify(args.game, args.start, args.count, args.folder), indent=2))
