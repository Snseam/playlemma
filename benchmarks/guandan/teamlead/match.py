"""Freeze before the pilot. Seal all predictions before producing any outcome file."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.continuation import match as old
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.lead import match as lead
from research.guandan import teamlead
from . import arena, stats

HERE = Path(__file__).resolve().parent
LOCK = HERE/'protocol.json'
JOBS = {'pilot':[86100001,13], 'test':[86110001,91]}


def definition():
    previous = old.definition()
    if (run.digest(old.LOCK) != '6853dc1ee707507f121f5dcb45330573c20d14f6798263a65e0397d2677ca4ee'
            or previous != json.loads(old.LOCK.read_text())['definition']):
        raise ValueError('Keep or V7 changed')
    sources = [Path(__file__), Path(arena.__file__), Path(stats.__file__), Path(teamlead.__file__)]
    return dict(jobs=JOBS, rules='GD108-v1 single deals, 2 + offset % 13', sides=[0,1],
                parent_protocol=run.digest(old.LOCK), upstream=dmc.identity()['danzero'],
                code={str(p.relative_to(run.ROOT)):run.digest(p) for p in sources},
                intervention='first pre-head lead disagreement per game, only one, then V7',
                simulation=dict(worlds=teamlead.WORLDS, players='V7 on all four seats until final score',
                 pool='remaining physical cards uniformly shuffled into public capacities',
                 randomness='SHA256 of acting hand, seat, level, sizes, public history and teamlead-1',
                 choice='take Keep iff summed paired team signed level improvement strictly positive'),
                labels='all forecasts sealed before outcomes; V7 and selected against same DanZero DMC',
                shadow='also record one forced alternative when declined, diagnostics only',
                pilot='must replay, swap hidden cards and reconstruct all sampled histories; no tuning',
                primary='test only, Team minus V7 signed levels per game, lower 95% bound above 0',
                secondary='head difference, actual next leader, level change per changed game and timing',
                bootstrap=dict(seed=12341, replicates=4000, unit='deal incl both sides and both policies',
                               method='multinomial percentile, include unchanged games'))


def cases(split):
    start, size = JOBS[split]
    for i in range(size):
        yield [(start+i, 2+i%13, side) for side in (0,1)]


def files(split):
    return [HERE/(split+s) for s in ('.predictions.jsonl','.seal.json','.outcomes.jsonl','.json')]


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def record(path, groups, evaluate):
    start = perf_counter()
    with path.open('x') as out:
        for i, group in enumerate(groups,1):
            dmc.guard()
            result = [evaluate(item) for item in group]
            print(json.dumps(result, separators=(',',':'), allow_nan=False), file=out, flush=True)
            if i%65 == 0:
                print(path.name,i,round(perf_counter()-start,3),flush=True)
    return round(perf_counter()-start,3)


def verify_seal(split):
    path, stamp, _, _ = files(split)
    seal = json.loads(stamp.read_text())
    if (seal['protocol'] != run.digest(LOCK) or seal['forecasts'] != run.digest(path)
            or seal['split'] != split or seal['n_deals'] != JOBS[split][1]):
        raise ValueError('forecast digest or schedule mismatch')
    return seal


def pilot_report():
    _, stamp, labels, report = files('pilot')
    verify_seal('pilot')
    ref = json.loads(report.read_text())
    counts = ref['checks']
    if (ref['seal'] != run.digest(stamp) or ref['outcomes'] != run.digest(labels)
            or counts['paired_games'] != 4*JOBS['pilot'][1] or counts['swaps'] < 1
            or counts['world_histories'] != counts['swaps']*teamlead.WORLDS):
        raise ValueError('pilot verification failed')
    return run.digest(report)


def execute(split, check):
    dmc.guard()
    if json.loads(LOCK.read_text())['definition'] != definition():
        raise ValueError('protocol does not match source files')
    pilot = pilot_report() if split == 'test' else None
    path, stamp, labels, report = files(split)
    players = lead.players()
    if not check:
        if any(p.exists() for p in files(split)):
            raise FileExistsError('protected study files')
        started = dmc.now()
        seconds = record(path, cases(split), lambda case: arena.forecast(case,players))
        run.write_json(stamp, dict(protocol=run.digest(LOCK), pilot=pilot, split=split,
                      n_deals=JOBS[split][1], started=started, forecast_s=seconds,
                      forecasts=run.digest(path), sealed=dmc.now()))
        print('sealed',split,run.digest(stamp),flush=True)
    seal = verify_seal(split)
    if seal['pilot'] != pilot:
        raise ValueError('different pilot')
    predictions = read_lines(path)
    if not check:
        label_start = dmc.now()
        seconds = record(labels, predictions, lambda pred: arena.outcome(pred,players))
    outcomes = read_lines(labels)
    start = perf_counter()
    checks = Counter()
    for i, groups in enumerate(zip(cases(split),predictions,outcomes,strict=True),1):
        dmc.guard()
        for case,pred,actual in zip(*groups,strict=True):
            arena.verify(case,pred,actual,players,checks,split=='pilot')
        if i%65 == 0:
            print('replayed',i,round(perf_counter()-start,3),flush=True)
    results = stats.summarize(predictions,outcomes)
    if (checks['paired_games'] != results['games'] or checks['swaps'] != results['changes'].get('offers',0)
            or checks['simulations_recomputed'] != results['simulated'].get('games',0)):
        raise ValueError('sample size mismatch')
    dmc.guard()
    core = dict(protocol=run.digest(LOCK), seal=run.digest(stamp), outcomes=run.digest(labels),
                checks=dict(checks), results=results)
    if check:
        saved = json.loads(report.read_text())
        if any(v != saved[k] for k,v in core.items()):
            raise ValueError('stored evidence mismatch')
    else:
        run.write_json(report,dict(**core, python=platform.python_version(), numpy=np.__version__,
                      label_start=label_start, forecast_s=seal['forecast_s'], outcome_s=seconds,
                      replay_and_stats_s=round(perf_counter()-start,3), finished=dmc.now()))
    print(split,checks,results['changes'],flush=True)


if __name__ == '__main__':
    dmc.guard()
    if sys.argv[1:] == ['freeze']:
        if any(p.exists() for split in JOBS for p in files(split)):
            raise FileExistsError('cannot freeze after evaluation')
        run.write_json(LOCK,dict(utc=dmc.now(),definition=definition()))
        print(run.digest(LOCK))
    elif len(sys.argv) == 2 and sys.argv[1] in JOBS:
        execute(sys.argv[1],False)
    elif len(sys.argv) == 3 and sys.argv[1]=='check' and sys.argv[2] in JOBS:
        execute(sys.argv[2],True)
    else:
        raise SystemExit('freeze | pilot | test | check <split>')
