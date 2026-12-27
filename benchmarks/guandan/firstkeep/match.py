"""Freeze the method, time a disjoint pilot, then freeze and play one fresh test."""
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
from . import arena

HERE = Path(__file__).resolve().parent
METHOD, LOCK = HERE/'design.json', HERE/'protocol.json'
PILOT, TEST = 86200001, 86210001


def design():
    if (run.digest(old.LOCK) != '6853dc1ee707507f121f5dcb45330573c20d14f6798263a65e0397d2677ca4ee'
            or old.definition() != json.loads(old.LOCK.read_text())['definition']):
        raise ValueError('changed Keep dependency')
    return dict(parent=run.digest(old.LOCK), opponent=dmc.identity()['danzero'],
                runner=run.digest(Path(__file__)), arena=run.digest(Path(arena.__file__)),
                rules='GD108-v1', level='2 + offset % 13', sides=[0,1], pairs=arena.PAIRS,
                policy='use first pre-head lead where Keep differs from V7 once, else V7; no rollouts',
                pilot=[PILOT,13], test_start=TEST,
                size='780 if generation + replay of 13 pilot deals <= 4.5 s, 520 otherwise',
                primary='test only: Once minus V7 mean signed team levels per game, lower 95% bound > 0',
                secondary='head difference, both marginal scores, trigger rate, elapsed and decision cost',
                bootstrap=dict(seed=12341, draws=4000, method='whole-deal multinomial percentile',
                               unit='both assignments and both policies, including unchanged games'))


def paths(split):
    return HERE/(split+'.jsonl'), HERE/(split+'.json')


def schedule(start,n):
    for i in range(n):
        yield [(p,start+i,2+i%13,s) for p in arena.PAIRS for s in (0,1)]


def protocol():
    trace, report = paths('pilot')
    data = json.loads(report.read_text())
    checks = data['result']['checks']
    if (data['lock']!=run.digest(METHOD) or data['trace']!=run.digest(trace)
            or checks['games']!=52 or checks['changed_swaps']<1):
        raise ValueError('pilot verification failed')
    elapsed = data['play_s']+data['replay_s']
    n = 780 if elapsed <= 4.5 else 520
    return dict(design=run.digest(METHOD), pilot=run.digest(report), pilot_s=round(elapsed,3),
                start=TEST, deals=n, seeds=list(range(TEST,TEST+n)), per_level=n//13)


def run_split(split, check):
    if split=='test':
        spec = protocol()
        if spec != json.loads(LOCK.read_text())['definition']:
            raise ValueError('schedule changed')
        start,n,lock = TEST,spec['deals'],LOCK
    else:
        start,n,lock = PILOT,13,METHOD
    trace,report = paths(split)
    players = lead.players()
    if not check:
        if trace.exists() or report.exists():
            raise FileExistsError('do not overwrite partial or finished records')
        started,t = dmc.now(),perf_counter()
        with trace.open('x') as out:
            for i,cases in enumerate(schedule(start,n),1):
                dmc.guard()
                rows = [arena.play(case,players[0]) for case in cases]
                print(json.dumps(rows,separators=(',',':'),allow_nan=False),file=out,flush=True)
                if i%130==0:
                    print('deals',i,round(perf_counter()-t,3),flush=True)
        elapsed = round(perf_counter()-t,3)
    t = perf_counter()
    records = [json.loads(s) for s in trace.read_text().splitlines()]
    result = arena.audit(records,schedule(start,n),players)
    audit_s = round(perf_counter()-t,3)
    dmc.guard()
    core = dict(result=result, lock=run.digest(lock), trace=run.digest(trace))
    if check:
        ref = json.loads(report.read_text())
        if any(ref[k]!=v for k,v in core.items()):
            raise ValueError('referee or summary mismatch')
    else:
        run.write_json(report,dict(**core, started=started, finished=dmc.now(), play_s=elapsed,
                       replay_s=audit_s, python=platform.python_version(), numpy=np.__version__))
    print(split,result['checks'],'audit seconds',audit_s)


def main(args):
    dmc.guard()
    spec = design()
    if args==['design']:
        if any(p.exists() for s in ('pilot','test') for p in paths(s)):
            raise FileExistsError('already evaluated')
        run.write_json(METHOD,dict(utc=dmc.now(),definition=spec))
        print(run.digest(METHOD))
        return
    if spec!=json.loads(METHOD.read_text())['definition']:
        raise ValueError('method changed')
    if args==['freeze']:
        if any(p.exists() for p in paths('test')):
            raise FileExistsError('test already opened')
        spec = protocol()
        run.write_json(LOCK,dict(utc=dmc.now(),definition=spec))
        print(run.digest(LOCK), spec['deals'], 'deals, pilot seconds',spec['pilot_s'])
    elif len(args)==1 and args[0] in ('pilot','test'):
        run_split(args[0],False)
    elif len(args)==2 and args[0]=='check' and args[1] in ('pilot','test'):
        run_split(args[1],True)
    else:
        raise SystemExit('design | pilot | freeze | test | check <split>')


if __name__=='__main__':
    main(sys.argv[1:])
