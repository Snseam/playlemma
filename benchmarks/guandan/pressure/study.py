"""Fixed public prediction diagnostic; no policy tuning or new player."""
from collections import Counter
import json
from pathlib import Path
import platform
from random import Random
import sys
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.continuation import match as old
from projects.guandan.game import deal
from . import diagnostic as diag

HERE = Path(__file__).resolve().parent
LOCK, MODEL = HERE/'protocol.json', HERE/'model.json'
JOBS = {'pilot': [86000001, 13], 'fit': [86010001, 260], 'holdout': [86020001, 260]}
PLAYERS = ['V7', 'Keep']


def definition():
    previous = old.definition()
    if (run.digest(old.LOCK) != '6853dc1ee707507f121f5dcb45330573c20d14f6798263a65e0397d2677ca4ee'
            or previous != json.loads(old.LOCK.read_text())['definition']):
        raise ValueError('Keep or V7 changed')
    return dict(rules='GD108-v1', role='prediction study only', jobs=JOBS, level='2+offset%13',
                players=PLAYERS, opponent='DanZero DMC', sides=[0,1], plan=diag.RULE,
                bootstrap=dict(seed=12341, replicates=4000, unit='whole deal, all four games',
                               method='percentiles, sum errors / sum triggers, fit model fixed'),
                parent_protocol=run.digest(old.LOCK), study=run.digest(Path(__file__)),
                features=run.digest(Path(diag.__file__)))


def paths(split):
    return tuple(HERE/f'{split}{s}' for s in ('.jsonl', '.events.jsonl', '.json'))


def schedule(split):
    start, size = JOBS[split]
    for i in range(size):
        yield [(p+'-DanZero', start+i, 2+i%13, s) for p in PLAYERS for s in (0,1)]


def label(row, case, pilot, checks):
    state = deal(case[1], case[2])
    frames, moves, starts = [], [], []
    changes = {e['step']:e for e in row['leads'] if e['choice'] != e['base']}
    items = {}
    for step, idx in enumerate(row['moves']):
        frames.append(state)
        moves.append(state.actions()[idx])
        if state.target is None:
            starts.append(step)
        if step in changes:
            obs, e = state.observe(), changes[step]
            x = diag.features(obs, e)
            if pilot:
                alt = dmc.permute(state, Random(9051+step))
                if x != diag.features(alt.observe(), e):
                    raise ValueError('hidden card leak')
                checks['swaps'] += int(alt.hands != state.hands)
            items[step] = dict(step=step, seat=obs.seat, first=not items, **x)
        state = state.play(idx)
    for a, b in zip(starts, starts[1:]+[len(frames)], strict=True):
        if a in items:
            items[a].update(diag.outcome(frames, moves, a, b, changes[a]))
    if any('reason' not in e for e in items.values()):
        raise ValueError('unlabeled event')
    return list(items.values())


def collect(split, trace):
    old.setup()
    checks, rates, blocks = Counter(), Counter(), []
    for line, cases in zip(trace.read_text().splitlines(), schedule(split), strict=True):
        dmc.guard()
        rows = json.loads(line)
        block = []
        for row, case in zip(rows, cases, strict=True):
            old.verify(row, case, checks, rates)
            if case[0] == 'Keep-DanZero':
                base = rows[case[-1]]
                items = label(row, case, split == 'pilot', checks)
                if items:
                    k = items[0]['step']
                    if base['moves'][:k] != row['moves'][:k] or base['moves'][k] == row['moves'][k]:
                        raise ValueError('first trigger not first divergence')
                elif base['moves'] != row['moves']:
                    raise ValueError('change without trigger')
                block.append(dict(seed=case[1], level=case[2], side=case[3],
                                  v7=base['net'], keep=row['net'], events=items))
        blocks.append(block)
    events = [e for b in blocks for g in b for e in g['events']]
    if (rates['changes'] != len(events) or rates['retaken'] != sum(1-e['failed'] for e in events)
            or rates['played'] != sum(bool(e['flags'].get('played')) for e in events)):
        raise ValueError('label mismatch with original scoring')
    return blocks, events, dict(checks), dict(rates)


def score(events, model):
    base = diag.predictions(events, model['type'], False)
    enhanced = diag.predictions(events, model['public'], True)
    for e, a, b in zip(events, base, enhanced, strict=True):
        if e['kind'] not in diag.KINDS[:3]:
            b = a
        e.update(type_p=a, public_p=b)


def ratios(data, weights):
    # Columns 1+ are sums of per-event quantities, column 0 is the count.
    table = np.array(data, dtype=float)
    total = table.sum(axis=0)
    samples = weights @ table
    samples = samples[samples[:,0] > 0]
    if not total[0]:
        return {}
    distribution = samples[:,1:]/samples[:,0:1]
    limits = np.quantile(distribution, [.025, .975], axis=0)
    return [dict(mean=total[j+1]/total[0], ci95=limits[:,j].tolist())
            for j in range(len(total)-1)]


def summary(blocks, scored):
    n = len(blocks)
    weights = np.random.default_rng(12341).multinomial(n, [1/n]*n, size=4000).astype(float)
    games = []
    for block in blocks:
        total = [len(block)]
        for k in ('v7','keep'):
            total.extend([sum(g[k] for g in block), sum(g[k]>0 for g in block)])
        total.extend([total[3]-total[1], total[4]-total[2]])
        games.append(total)
    metrics = ratios(games, weights)
    report = dict(deals=n, games=4*n, scores={p:dict(net=metrics[2*i],head=metrics[2*i+1])
                                              for i,p in enumerate(['V7','Keep','difference'])})
    for key in ('all','first'):
        kinds, reasons, success = Counter(), Counter(), Counter()
        data = []
        for block in blocks:
            values = [0]*7
            for g in block:
                for e in (g['events'] if key == 'all' else g['events'][:1]):
                    kinds[e['kind']] += 1
                    reasons[e['reason']] += 1
                    success[e['kind']] += 1-e['failed']
                    values[0] += 1
                    values[1] += e['failed']
                    values[2] += g['keep']-g['v7']
                    values[3] += int(g['keep']>0)-int(g['v7']>0)
                    if scored:
                        a = (e['type_p']-e['failed'])**2
                        b = (e['public_p']-e['failed'])**2
                        values[4] += a
                        values[5] += b
                        values[6] += b-a
            data.append(values)
        metrics = ratios(data, weights)
        names = ['failed','net_change','head_change']
        if scored:
            names += ['brier_type','brier_public','brier_difference']
        report[key] = dict(events=sum(kinds.values()), kinds=kinds, retaken=success, reasons=reasons,
                           **dict(zip(names, metrics)))
    return report


def run_split(split, check=False):
    dmc.guard()
    spec = definition()
    if json.loads(LOCK.read_text())['definition'] != spec:
        raise ValueError('study changed')
    trace, event_path, output = paths(split)
    model = None
    if split != 'pilot':
        pilot = json.loads(paths('pilot')[2].read_text())
        if pilot['protocol'] != run.digest(LOCK) or not pilot['checks']['swaps']:
            raise ValueError('pilot required')
    if split == 'holdout':
        model = json.loads(MODEL.read_text())
        if (model['protocol'] != run.digest(LOCK) or model['fit_events'] != run.digest(paths('fit')[1])
                or run.digest(MODEL) != json.loads(paths('fit')[2].read_text())['model']):
            raise ValueError('training changed')
    if not check:
        if output.exists() or event_path.exists():
            raise FileExistsError('protected')
        old.setup()
        start, started = perf_counter(), dmc.now()
        with trace.open('x') as out:
            for i,cases in enumerate(schedule(split), 1):
                dmc.guard()
                print(json.dumps([old.play(c) for c in cases], separators=(',', ':'), allow_nan=False),
                      file=out, flush=True)
                if i%130 == 0:
                    print(split, i, round(perf_counter()-start, 3), flush=True)
        elapsed = perf_counter()-start
    start = perf_counter()
    blocks, events, checks, rates = collect(split, trace)
    if model:
        score(events, model)
    payload = ''.join(json.dumps(b, separators=(',', ':'), allow_nan=False)+'\n' for b in blocks)
    if not check:
        with event_path.open('x') as f:
            f.write(payload)
    if split == 'fit':
        frozen = dict(protocol=run.digest(LOCK), fit_events=run.digest(event_path),
                      type=diag.fit(events, False), public=diag.fit(events, True))
        if check:
            if frozen != json.loads(MODEL.read_text()):
                raise ValueError('model fit mismatch')
        else:
            run.write_json(MODEL, frozen)
    dmc.guard()
    result = dict(protocol=run.digest(LOCK), model=run.digest(MODEL) if split != 'pilot' else None,
                  trace=run.digest(trace), events=run.digest(event_path), checks=checks, rates=rates,
                  result=summary(blocks, bool(model)))
    if check:
        ref = json.loads(output.read_text())
        if payload != event_path.read_text() or any(ref[k] != v for k,v in result.items()):
            raise ValueError('evidence changed')
    else:
        run.write_json(output, dict(started=started, wall_s=round(elapsed,3),
                       replay_and_analysis_s=round(perf_counter()-start,3), python=platform.python_version(),
                       numpy=np.__version__, **result))
    print(split, checks, rates, flush=True)


if __name__ == '__main__':
    dmc.guard()
    if sys.argv[1:] == ['freeze']:
        if any(p.exists() for s in JOBS for p in paths(s)):
            raise FileExistsError('already evaluated')
        run.write_json(LOCK, dict(utc=dmc.now(), definition=definition()))
        print(run.digest(LOCK))
    elif sys.argv[1:] == ['study']:
        run_split('fit')
        run_split('holdout')
    elif len(sys.argv) == 2 and sys.argv[1] in JOBS:
        run_split(sys.argv[1])
    elif len(sys.argv) == 3 and sys.argv[1] == 'check' and sys.argv[2] in JOBS:
        run_split(sys.argv[2], True)
    else:
        raise SystemExit('freeze, pilot, study, fit, holdout, check <split>')
