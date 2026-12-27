"""Parallel public-view preprocessing for a development-only intervention study."""
from hashlib import sha256
from pathlib import Path
import json
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'projects/guandan/cards.py').exists())
sys.path.insert(0, str(ROOT))
from projects.guandan.game import deal
from research.guandan.proposals import propose
from benchmarks.guandan.proposals import audit


def data():
    src = ROOT/'benchmarks/guandan/proposals/dev_deals.jsonl'
    return [json.loads(line) for line in src.read_text().splitlines()]


def fingerprint(obs):
    return sha256(repr(obs).encode()).hexdigest()


def shortlist(obs):
    """Only the observer's public information enters the sampler."""
    values = propose(obs, draws=128, swaps=512)
    top = sorted(values, key=values.get, reverse=True)[:48]
    return [[hands, round(values[hands], 7)] for hands in top]


def examples(row):
    records = []
    state = deal(row['seed'], row['level'])
    for action in row['moves']:
        obs = state.observe()
        if (not obs.order and len(obs.hand) <= 12 and sum(obs.counts)-len(obs.hand) <= 22
                and len(obs.moves) > 1 and max(len(m.cards) for m in obs.moves) < len(obs.hand)):
            records.append([fingerprint(obs), shortlist(obs)])
        state = state.play(action)
    if row['order'] != list(state.order):
        raise ValueError('replay changed')
    return row['seed'], records


if __name__ == '__main__':
    _, game, start, count, folder, _, workers = sys.argv[1:]
    if game != 'guandan':
        raise ValueError(game)
    audit.examples, audit.data = examples, data
    audit.run(int(start), int(count), Path(folder), int(workers))
