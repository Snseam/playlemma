"""Post-hoc cache audit of every non-split DanLM deal, without reselection."""
import json
from math import comb
import os
from pathlib import Path
from time import perf_counter
from . import match
from benchmarks.guandan import run


def audit():
    pair = 'V6-DanLM'
    target = match.HERE / 'decisive.json'
    path = match.HERE / f'{pair}.jsonl'
    if json.loads((match.HERE/'protocol.json').read_text())['definition'] != match.protocol():
        raise ValueError('policy mismatch')
    if json.loads(path.with_suffix('.json').read_text())['digest'] != run.digest(path):
        raise ValueError('trace mismatch')
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    events, predict = match.initialize(pair, cached=False)
    start = perf_counter()
    outcomes = []
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        if left['net'] * right['net'] < 0:
            continue
        marker = os.getenv('GD_STOP')
        if marker and Path(marker).exists():
            raise SystemExit('campaign stopped')
        for row in (left, right):
            events.clear()
            match.audit((pair, row['seed'], row['level'], row['side']), row, rerun=True)
            if events != row['events']:
                raise ValueError('uncached search differed')
        outcomes.append([left['seed'], left['net'], right['net']])
    if predict.cache_info().hits:
        raise ValueError('cache was not disabled')
    n = len(outcomes)
    wins = sum(int(x > 0) for _,x,y in outcomes)
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins,n-wins)+1)) / 2**n)
    report = dict(digest=run.digest(path), outcomes=outcomes,
                  no_cache_games=2*n, wins_both=wins, lost_both=n-wins,
                  sign_test_two_sided_posthoc=p, wall_s=round(perf_counter()-start,3))
    if target.exists():
        expected = json.loads(target.read_text())
        if any(v != expected[k] for k,v in report.items() if k!='wall_s'):
            raise ValueError('cache audit changed')
    else:
        run.write_json(target, report)
    print({k:v for k,v in report.items() if k!='outcomes'})


if __name__ == '__main__':
    audit()
