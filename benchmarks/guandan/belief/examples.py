"""Finite standard-library preprocessing, also runs in the isolated CI guard."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
import gzip
import json
import os
import platform
import sys

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).parent.name == 'experiments' else Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from projects.guandan.game import deal
from research.guandan.allocation import Context

HERE = ROOT / 'benchmarks/guandan/belief'
NEGATIVES = 15


def examples(row):
    # The referee is the only owner of training labels. Never pass state
    # or seed to the feature extractor or give choices to the actor.
    state = deal(row['seed'], row['level'])
    rng = Random(row['seed'] + 710)
    records = []
    for t, action in enumerate(row['moves']):
        if state.order:
            break
        obs = state.observe()
        if sum(obs.counts) <= 36 and t % 2 == 0:
            others = sorted(i for i in range(4) if i != obs.seat)
            pool = [c for p in others for c in state.hands[p]]
            for p in others:
                n = obs.counts[p]
                if n > 12:
                    continue
                context = Context.from_view(obs, p)
                hands = [state.hands[p]] + [tuple(sorted(rng.sample(pool, n))) for _ in range(NEGATIVES)]
                records.append([t, p, [context.features(h) for h in hands]])
        state = state.play(action)
    return row['seed'], records


def data():
    return [json.loads(line) for split in ('train', 'validation')
            for line in (HERE / f'{split}.jsonl').read_text().splitlines()]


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
                   groups=total, negatives=NEGATIVES, sha256=sha256(path.read_bytes()).hexdigest(),
                   wall_s=round(perf_counter()-begin, 3))
    (folder/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(receipt, flush=True)


if __name__ == '__main__':
    _, game, start, count, folder, _, workers = sys.argv[1:]
    if game != 'guandan':
        raise ValueError(game)
    run(int(start), int(count), Path(folder), int(workers))
