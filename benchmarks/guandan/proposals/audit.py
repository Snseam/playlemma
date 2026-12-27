"""Measure the quality of the world shortlist before any DanLM compatibility checks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json
import math
import platform
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'projects/guandan/cards.py').exists())
sys.path.insert(0, str(ROOT))
from projects.guandan.cards import BOMBS, legal
from projects.guandan.game import deal
from research.guandan.proposals import propose

GRID = {'random112': (112, 0), 'swap144': (64, 80), 'random512': (512, 0), 'swap640': (128, 512)}


def data():
    src = ROOT/'benchmarks/guandan/belief/validation.jsonl'
    return [json.loads(line) for line in src.read_text().splitlines()]


def outcomes(hand, level):
    moves = legal(hand, level)
    return (any(m.kind in BOMBS for m in moves),
            any(len(m.cards) == len(hand) for m in moves))


def evaluate(obs, scores, true):
    # Only this evaluator gets the true residual hands. Calculate three
    # prediction errors and the distance of the closest of 32 retained worlds.
    chosen = sorted(scores, key=scores.get, reverse=True)[:32]
    weights = [math.exp(.44*(scores[h]-scores[chosen[0]])) for h in chosen]
    weights = [w/sum(weights) for w in weights]
    others = [p for p in range(4) if p != obs.seat]
    n = sum(obs.counts)-len(obs.hand)
    missed = [0] * len(chosen)
    squared = bomb_error = finish_error = 0.
    for p in others:
        expected = Counter()
        actual = Counter(true[p])
        bomb = finish = 0.
        for i, (hands, w) in enumerate(zip(chosen, weights, strict=True)):
            for c in hands[p]:
                expected[c] += w
            missed[i] += sum((actual - Counter(hands[p])).values())
            b, f = outcomes(hands[p], obs.level)
            bomb += b*w
            finish += f*w
        real_b, real_f = outcomes(true[p], obs.level)
        bomb_error += (real_b-bomb)**2/3
        finish_error += (real_f-finish)**2/3
        squared += sum((actual[c]-expected[c])**2 for c in (actual.keys() | expected.keys()))/n
    return [round(x, 9) for x in (squared, bomb_error, finish_error, min(missed)/n)]


def examples(row):
    state = deal(row['seed'], row['level'])
    records = []
    for j, action in enumerate(row['moves']):
        if state.order:
            break
        obs = state.observe()
        if (len(obs.hand) <= 12 and sum(obs.counts)-len(obs.hand) <= 22 and len(obs.moves) > 1
                and max(len(m.cards) for m in obs.moves) < len(obs.hand)):
            records.append([j, {name: evaluate(obs, propose(obs, *params), state.hands)
                                for name, params in GRID.items()}])
        state = state.play(action)
    return row['seed'], records


def run(start, count, folder, workers):
    rows = data()[start:start+count]
    if len(rows) != count or not 1 <= workers <= 36:
        raise ValueError('invalid slice')
    begin = perf_counter()
    path = folder/'examples.jsonl.gz'
    total = 0
    with ProcessPoolExecutor(workers) as pool, gzip.open(path, 'xt', compresslevel=2) as out:
        for seed, records in pool.map(examples, rows):
            print(json.dumps([seed, records], separators=(',', ':')), file=out)
            total += len(records)
    receipt = dict(python=platform.python_version(), start=start, count=count, workers=workers,
                   groups=total, sha256=sha256(path.read_bytes()).hexdigest(),
                   wall_s=round(perf_counter()-begin, 3))
    (folder/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(receipt, flush=True)


if __name__ == '__main__':
    _, game, start, count, folder, _, workers = sys.argv[1:]
    if game != 'guandan':
        raise ValueError(game)
    run(int(start), int(count), Path(folder), int(workers))
