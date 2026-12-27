"""Frozen V7 ablation and optional independent V5 supervision, Python 3.12."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time, sleep

from benchmarks.guandan import run
from benchmarks.guandan.initiative import collect, train
from projects.guandan.game import deal
from research.guandan.initiative import FEATURES, Player
from .policy import restrict

HERE = Path(__file__).resolve().parent
FREEZE = HERE/'protocol.json'
PAIRS = ('Take-V5', 'V7-V5', 'Take-V7')
JOBS = {'pilot': (85500001, 13), 'local': (85510001, 3120),
        'nodePilot': (85500051, 13), 'node': (85520001, 9360),
        'trainPilot': (85500081, 26), 'train': (85530001, 5850)}
SOURCES = [*run.SOURCES, 'engines/guandan/tempo.py', 'engines/guandan/structure.py',
           'engines/guandan/rerank.py', 'engines/guandan/endgame.py',
           'research/guandan/initiative.py', 'deploy/experiments/guard.py',
           *['benchmarks/guandan/initiative/'+p for p in ('collect.py','train.py','model.json','protocol.json')],
           *['benchmarks/guandan/takeover/'+p for p in ('policy.py','arena.py','entry.py','report.py')]]
PLAN = dict(rules='GD108-v1', jobs={k:list(v) for k,v in JOBS.items()},
            player='Take permits V7 pass-to-take only on opposing leader before first exit',
            pairs=list(PAIRS), sides=[0,1], levels='2 + offset % 13',
            primary='Take-V5 paired 95% lower bounds > 0 net and > 0.5 head on local; node separate',
            secondary='V7-V5, Take-V7, Take vs V7 paired difference against common V5',
            attribution='positive Take-V5 alone cannot establish dominance over V7',
            resample=run.PLAN['bootstrap'], train='first 5200 V5 self-play for fit; last 650 validation; never used in frozen tests')


def definition():
    old = json.loads((collect.HERE/'protocol.json').read_text())['definition']['sha256']
    current = {name:run.digest(run.ROOT/name) for name in SOURCES}
    if any(h != old[p] for p,h in current.items() if p in old):
        raise ValueError('original V7 dependency changed')
    return dict(plan=PLAN, sha256=current)


def verify():
    if json.loads(FREEZE.read_text())['definition'] != definition():
        raise ValueError('experiment has changed')


@lru_cache(maxsize=1)
def model():
    obj = json.loads(train.MODEL.read_text())
    if obj['features'] != list(FEATURES) or obj['margin'] != .4:
        raise ValueError('V7 parameter mismatch')
    return Player(obj)


def records(args):
    """Share an identical public prefix strictly until a decision differs.

    Only the referee knows the starting state. At every fork policies compute
    exactly the same function of Observation as in standalone play.
    """
    seed, level = args
    start = process_time()
    rows = [dict(pair=pair, side=side, moves=[], changes=[], options=[0,0])
            for pair in PAIRS for side in (0,1)]
    seats = [row['pair'].split('-') for row in rows]
    todo = [(deal(seed,level), list(range(len(rows))))]
    visited = 0
    while todo:
        state, indices = todo.pop()
        if state.turn is None:
            for i in indices:
                r = rows[i]
                r.update(net=state.scores[r['side']], order=list(state.order))
            continue
        obs = state.observe()
        visited += 1
        full, proof = model().decide(obs)
        base = full if proof is None else proof[0]
        decisions = {'V5':base, 'V7':full, 'Take':restrict(obs, base, full)}
        forks = {}
        for i in indices:
            r = rows[i]
            team = obs.seat % 2 ^ r['side']
            who = seats[i][team]
            a = decisions[who]
            if proof is not None:
                r['options'][team] += 1
            if a != base:
                r['changes'].append([len(obs.history), team, obs.seat, obs.leader, base, a])
            r['moves'].append(a)
            forks.setdefault(a, []).append(i)
        for action, group in forks.items():
            todo.append((state.play(action), group))
    return dict(seed=seed, level=level, rows=rows, nodes=visited, cpu_s=round(process_time()-start, 6))


def supervised(args):
    return collect.interventions(*args)


def scheduled(job):
    start,count = JOBS[job]
    return [(start+i, 2+i%13) for i in range(count)]


def throttle():
    collect.check()
    if sys.platform == 'darwin':
        # Defer if the machine is saturated; nice(16) handles shorter bursts.
        while os.getloadavg()[0] > 2.0 * os.cpu_count():
            collect.check()
            sleep(2)


def generate(job, folder, workers=1):
    verify()
    jobs = scheduled(job)
    training = job.startswith('train')
    if not 1 <= workers <= 36 or (workers > 1 and (sys.platform != 'linux' or str(folder) != '/out')):
        raise ValueError('local operation must be serial')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'games.jsonl.gz'
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    fn = supervised if training else records
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    visited = total = 0
    try:
        data = pool.map(fn, jobs) if pool else map(fn, jobs)
        with gzip.open(path, 'xt', compresslevel=3) as out:
            for i, item in enumerate(data, 1):
                throttle()
                total += len(item['frames'] if training else item['rows'])
                visited += item.get('nodes', 0)
                print(json.dumps(item, separators=(',', ':'), allow_nan=False), file=out)
                if i % 260 == 0:
                    out.flush()
                    print(job, i, 'deals', round(perf_counter()-start, 3), flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    receipt = dict(job=job, deals=len(jobs), games_or_labels=total, shared_nodes=visited,
                   started=started, wall_s=round(perf_counter()-start,3), workers=workers,
                   python=platform.python_version(), machine=platform.machine(),
                   protocol=run.digest(FREEZE), data=run.digest(path))
    run.write_json(folder/'receipt.json', receipt)
    print(receipt, flush=True)


def read(job, folder):
    verify()
    meta = json.loads((folder/'receipt.json').read_text())
    path = folder/'games.jsonl.gz'
    if (meta['job'] != job or meta['data'] != run.digest(path)
            or meta['protocol'] != run.digest(FREEZE) or meta['deals'] != JOBS[job][1]):
        raise ValueError('receipt mismatch')
    total = 0
    with gzip.open(path, 'rt') as src:
        for line, (seed,level) in zip(src, scheduled(job), strict=True):
            item = json.loads(line)
            if (item['seed'],item['level']) != (seed,level):
                raise ValueError('deal mismatch')
            total += len(item['frames'] if job.startswith('train') else item['rows'])
            yield item
    if total != meta['games_or_labels']:
        raise ValueError('missing data')


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'freeze':
        if any(HERE.glob('*/receipt.json')):
            raise FileExistsError('already evaluated')
        run.write_json(FREEZE, dict(utc=datetime.now(timezone.utc).isoformat(), definition=definition()))
    elif command in ('pilot','local'):
        if command == 'local' and not (HERE/'pilot/report.json').exists():
            raise ValueError('verify pilot first')
        generate(command, HERE/command)
    else:
        raise ValueError('invalid local stage')
