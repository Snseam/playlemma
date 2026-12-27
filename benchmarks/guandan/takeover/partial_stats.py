"""Fast descriptive check of an incomplete batch, never used for acceptance."""
import gzip
import json
from math import sqrt
from statistics import fmean, stdev
from benchmarks.guandan import run
from .arena import HERE, PAIRS, verify


def descriptive(values):
    mu = fmean(values)
    width = 1.96 * stdev(values) / sqrt(len(values))
    return dict(mean=mu, paired_normal_95=[mu-width,mu+width])


def main():
    verify()
    folder = HERE/'local'
    path = folder/'partial.jsonl.gz'
    meta = json.loads((folder/'partial.json').read_text())
    if run.digest(path) != meta['digest']:
        raise ValueError('partial digest changed')
    scores = {p:([],[]) for p in PAIRS}
    with gzip.open(path,'rt') as f:
        for line in f:
            rows = json.loads(line)['rows']
            for i,p in enumerate(PAIRS):
                a, b = (r['net'] for r in rows[2*i:2*i+2])
                scores[p][0].append((a+b)/2)
                scores[p][1].append(((a>0)+(b>0))/2)
    summary = dict(note='incomplete; descriptive only; normal SE across whole deals; not the frozen bootstrap',
                   deals=meta['deals'], expected=meta['expected'],
                   results={p:dict(net=descriptive(s), head=descriptive(w)) for p,(s,w) in scores.items()})
    dst = folder/'descriptive.json'
    if dst.exists():
        if json.loads(dst.read_text()) != summary:
            raise ValueError('statistics changed')
    else:
        run.write_json(dst, summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
