"""Evaluate a fixed shortlist by averaging paired squared losses over decisions."""
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
import gzip
import json

from .audit import GRID, data

HERE = Path(__file__).parent
METRICS = ['face_mse_per_card', 'bomb_brier', 'finish_brier', 'min_error_fraction']


def report():
    base = HERE/'compute/trial'
    meta = json.loads((base/'receipt.json').read_text())
    blob = (base/'examples.jsonl.gz').read_bytes()
    if sha256(blob).hexdigest() != meta['sha256']:
        raise ValueError('transfer mismatch')
    rows = [json.loads(s) for s in gzip.decompress(blob).splitlines()]
    if [r[0] for r in rows] != [r['seed'] for r in data()]:
        raise ValueError('deal order mismatch')
    lengths = [len(r[1]) for r in rows]
    if sum(lengths) != meta['groups']:
        raise ValueError('frame count mismatch')
    result = dict(deals=len(rows), nonempty_deals=sum(bool(x) for x in lengths),
                  frames=sum(lengths), metrics=METRICS, bootstrap_seed=12341,
                  replicates=4000, lower_is_better=True, results={})

    for name in GRID:
        scores = {}
        for i, label in enumerate(METRICS):
            # Paired differences vs the 112-draw reference, resampling
            # complete deals (including any empty ones).
            totals = [(len(frames), sum(frame[name][i]-frame['random112'][i] for _, frame in frames))
                      for _,frames in rows]
            value = mean(frame[name][i] for _,frames in rows for _,frame in frames)
            rng = Random(result['bootstrap_seed'])
            boots = []
            for _ in range(result['replicates']):
                sample = rng.choices(totals, k=len(rows))
                n = sum(t[0] for t in sample)
                if n:
                    boots.append(sum(t[1] for t in sample)/n)
            boots.sort()
            k = len(boots)//40
            scores[label] = dict(mean=value, diff=sum(t[1] for t in totals)/sum(lengths),
                                 ci95_diff=[boots[k], boots[-1-k]])
        result['results'][name] = scores
    return result


if __name__ == '__main__':
    path = HERE/'report.json'
    result = report()
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError('summary mismatch')
    else:
        with path.open('x') as f:
            print(json.dumps(result, indent=2), file=f)
    print(json.dumps(result, indent=2))
