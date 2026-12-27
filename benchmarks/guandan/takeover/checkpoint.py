"""Preserve only whole, schedule-checked deals from a timed-out local gzip stream.

Never write to the attempted schedule or its official report. The checkpoint
contains no confidence statement and cannot be submitted as a completed test.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import zlib

from benchmarks.guandan import run
from .arena import HERE, JOBS, PAIRS, scheduled, verify


def recover(folder):
    verify()
    if (folder/'receipt.json').exists():
        raise FileExistsError('complete batch: use report')
    src = folder/'games.jsonl.gz'
    inflater = zlib.decompressobj(wbits=31)
    decoded = inflater.decompress(src.read_bytes())
    lines = decoded.split(b'\n')[:-1]
    if not lines or len(lines) >= JOBS['local'][1]:
        raise ValueError('expected partial data only')
    stats = {name:Counter() for name in PAIRS}
    plan = scheduled('local')
    cases = [(p,s) for p in PAIRS for s in range(2)]
    for i, line in enumerate(lines):
        item = json.loads(line)
        if (item['seed'], item['level']) != plan[i]:
            raise ValueError('wrong deal at checkpoint')
        for row,(pair,side) in zip(item['rows'],cases,strict=True):
            if (row['pair'],row['side']) != (pair,side):
                raise ValueError('wrong assignment')
            order = row['order']
            if sorted(order) != [0,1,2,3]:
                raise ValueError('invalid finish order')
            expected = (1 if order[0]%2 == side else -1)*(4-order.index(order[0]^2))
            if row['net'] != expected:
                raise ValueError('incorrect score')
            stats[pair].update(games=1, head=int(expected>0), net=expected)
    prefix = folder/'partial.jsonl.gz'
    with prefix.open('xb') as out:
        out.write(gzip.compress(b'\n'.join(lines)+b'\n', compresslevel=1, mtime=0))
    result = dict(state='incomplete; schedule and score checks only', deals=len(lines),
                  expected=len(plan), games=len(cases)*len(lines), next_seed=plan[len(lines)][0],
                  source_sha256=run.digest(src), digest=run.digest(prefix), counts=stats)
    run.write_json(folder/'partial.json', result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    recover(HERE/'local')
