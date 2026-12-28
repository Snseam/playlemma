"""Frozen three-arm GD108 evaluation. Each row contains both assignments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from multiprocessing import get_context
import platform
import subprocess
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.frontier import external
from benchmarks.guandan.opponent import reserve
from benchmarks.guandan.v9 import match as prev
from research.guandan.v9.ensemble import Player as V9
from research.guandan.v10.build import ROOT, BASE, BENCH, digest
from research.guandan.v10.policy import Player

LOCK = BENCH / 'protocol.json'
ARMS = {
    'direct': ('V10-V9', 101700001, 6500),
    'partner': ('V10+R-V9+R', 101800001, 3120),
    'DanLM': ('V10-DanLM', 101900001, 650),
}
V9_PROTOCOL = 'dbdece8537d2d7ae37583c7a0f484b4aee43fd1d470d9fa0ff7331c5ca5ef508'


def manifest():
    files = [prev.LOCK, prev.BENCH / 'match.py', BENCH.parent / 'opponent.py']
    files.extend(p for p in BASE.iterdir() if p.suffix in {'.py', '.cpp', '.hpp'})
    files.extend(p for p in BENCH.rglob('*') if p.is_file() and (
        p.suffix == '.py' or p.parent.name in ('one', 'two') or p.name.startswith('dev-')
        or p.name in ('settings.json', 'tests.txt', 'forecast.json')))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def definition():
    prev.verify()
    if digest(prev.LOCK) != V9_PROTOCOL:
        raise ValueError('unexpected V9 reference')
    return dict(
        rules=run.RULES, challenger='V10 team, fixed two-member feed-forward policy, no search',
        reference='V9 frozen ensemble, no search', arms={
            k: dict(pair=pair, start=start, deals=n) for k, (pair, start, n) in ARMS.items()
        },
        pairing='Same deal, opener and level (2 + offset % 13), each side 0 then 1.',
        primary='Direct vs V9. Both paired 95% lower bounds above parity: team first > 0.5 AND mean signed level > 0.',
        secondary='Partner is exploratory. DanLM v1 is a non-commercial external regression test with the same two thresholds. No pooling or cross-arm multiplicity claim.',
        partner='Reserve policy on both sides at seats with seat // 2 == (offset // 13) % 2. Fixed across the two games. Reverse the two model seats.',
        bootstrap=dict(seed=prev.BOOT, replicates=prev.REPS, method='percentile per arm, resampling whole deals'),
        extra='Bonferroni marginal 97.5% intervals within each arm, two-sided sign test on sweeps. No interim choices or sample extension.',
        audit='Replay all actions. Independently rerun both policies on offsets 0,1,2 and multiples of 100 for both assignments in each arm.',
        operating_point=json.loads((BENCH/'settings.json').read_text()),
        files=manifest(), external={n: v[1] for n, v in external.FILES.items() if n.startswith('lm/')})


def verify():
    if json.loads(LOCK.read_text())['definition'] != definition():
        raise ValueError('frozen inputs changed')


def paths(arm):
    return BENCH / f'heldout-{arm}.jsonl', BENCH / f'heldout-{arm}.json'


def freeze():
    if LOCK.exists() or any(BENCH.glob('heldout-*')):
        raise FileExistsError('refusing retrospective freeze')
    Player()
    V9()
    checks = external.DanLM().check()
    env = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               compiler=subprocess.check_output(['clang++', '--version'], text=True).splitlines()[0])
    run.write_json(LOCK, dict(utc=prev.timestamp(), definition=definition(),
                              danlm_fixtures=checks, environment=env))
    print('frozen', digest(LOCK), checks, flush=True)


@cache
def actors(arm, half):
    new = Player()
    if arm == 'partner':
        old = V9()
        return (lambda o: reserve(o) if o.seat // 2 == half else new(o),
                lambda o: reserve(o) if o.seat // 2 == half else old(o))
    return new, (external.DanLM() if arm == 'DanLM' else V9())


def paired(task):
    arm, i = task
    pair, start, _ = ARMS[arm]
    half = (i // 13) % 2 if arm == 'partner' else 0
    run.PLAYERS.update(zip(pair.split('-'), actors(arm, half), strict=True))
    return dict(index=i, games=[run.game(pair, start+i, 2+i%13, side) for side in (0, 1)])


def play(workers):
    verify()
    if any(BENCH.glob('heldout-*')):
        raise FileExistsError('no overwrites or resampling')
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        for arm, (_, _, count) in ARMS.items():
            trace, report = paths(arm)
            rows = []
            start = prev.timestamp()
            before = perf_counter()
            with trace.open('x') as f:
                for row in pool.map(paired, ((arm, i) for i in range(count)), chunksize=2):
                    rows.append(row)
                    f.write(json.dumps(row, separators=(',', ':')) + '\n')
                    if len(rows) % (65 if arm == 'DanLM' else 520) == 0 or len(rows) == count:
                        f.flush()
                        print(arm, len(rows), count, round(perf_counter()-before, 2), flush=True)
            elapsed = perf_counter() - before
            verify()
            run.write_json(report, dict(arm=arm, start=start, end=prev.timestamp(), workers=workers,
                                        seconds=elapsed, sha256=digest(trace), protocol=digest(LOCK),
                                        results=prev.stats(rows)))
            print('completed', arm, digest(report), flush=True)


def audit_pair(task):
    arm, scope, i, row = task
    pair, start, _ = ARMS[arm]
    if i != row['index']:
        raise ValueError('index mismatch')
    sample = scope == 'full' or (scope == 'sample' and (i < 3 or i % 100 == 0))
    recomputed = paired((arm, i))['games'] if sample else None
    actions = 0
    for side, g in zip((0, 1), row['games'], strict=True):
        replay = run.game(pair, start+i, 2+i%13, side, replay=g['moves'])
        if len(g['policy_ns']) != 2 or min(g['policy_ns']) <= 0:
            raise ValueError('missing timing')
        for k in replay.keys() - {'policy_ns'}:
            if replay[k] != g[k] or (sample and recomputed[side][k] != g[k]):
                raise ValueError((arm, i, side, k))
        actions += len(g['moves'])
    return [2, actions, 2*sample, actions*sample]


def check(scope, workers):
    verify()
    print('protocol', digest(LOCK), 'stage', scope, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        for arm, (_, _, count) in ARMS.items():
            trace, report = paths(arm)
            stored = json.loads(report.read_text())
            if (stored['arm'] != arm or stored['protocol'] != digest(LOCK)
                    or stored['sha256'] != digest(trace)):
                raise ValueError('wrong protocol, arm or trace')
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            if len(rows) != count or prev.stats(rows) != stored['results']:
                raise ValueError('bad report')
            jobs = ((arm, scope, i, r) for i, r in enumerate(rows))
            totals = np.sum(list(pool.map(audit_pair, jobs, chunksize=8)), axis=0)
            print(arm, digest(report), 'replay games, actions, recomputed games, actions',
                  *totals.tolist(), flush=True)
    verify()
    print('verified', prev.timestamp(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'play', 'check', 'sample', 'full'))
    p.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    if args.stage == 'freeze':
        freeze()
    elif args.stage == 'play':
        play(args.workers)
    else:
        check(args.stage, args.workers)
