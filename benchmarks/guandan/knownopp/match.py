"""Seal predictions for both opponent models before resolving either real branch."""
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.firstkeep import match as first
from benchmarks.guandan.lead import match as lead
from benchmarks.guandan.teamlead import match as team
from . import paired

HERE = Path(__file__).resolve().parent
DESIGN, LOCK = HERE/'design.json',HERE/'protocol.json'
PILOT, START = 86300001,86310001


def design():
    if (run.digest(first.METHOD)!='d1573f6a765ee930de81b090f674a5c13493174db49f71b27b155d77782f6f13'
            or first.design()!=json.loads(first.METHOD.read_text())['definition']
            or run.digest(team.LOCK)!='b22e3f66c3b80ec426fff45a804bc7c7235513fed00be9f6697fd87c44649102'
            or team.definition()!=json.loads(team.LOCK.read_text())['definition']):
        raise ValueError('changed dependency')
    return dict(first=run.digest(first.METHOD), team=run.digest(team.LOCK),
                runner=run.digest(Path(__file__)), paired=run.digest(Path(paired.__file__)),
                opponent=dmc.identity()['danzero'], pilot=[PILOT,13], test_first=START,
                size='156 if pilot forecast + labels + replay <= 21s, 104 otherwise',
                hard_limits_s=dict(pilot=70,test=375, reserve_before_062158_CST=140),
                rules='GD108-v1 independent deals, 2 + offset % 13, sides 0 and 1',
                root='first pre-head V7 vs Keep lead disagreement, compare alternative minus V7 once',
                simulation='same six public allocations, V7 team, V7 or DMC opponents to full score',
                action='mean predicted difference > 0 takes alternative, ties retain V7',
                primary='on triggers: upper 95% bound of known_dmc minus all_v7 MSE < 0',
                secondary='direction, ties, costs, all assignments incl unchanged team score and head',
                bootstrap='whole deals with both assignments, multinomial 4000 draws, seed 12341, '
                          'percentiles, MSE weighted per trigger, discard empty MSE draws only')


def paths(split):
    return [HERE/(split+s) for s in ('.predictions.jsonl','.seal.json','.outcomes.jsonl','.json')]


def protocol():
    predictions,stamp,labels,report = paths('pilot')
    ref = json.loads(report.read_text())
    seal = json.loads(stamp.read_text())
    if (ref['seal']!=run.digest(stamp) or ref['outcomes']!=run.digest(labels)
            or seal['forecasts']!=run.digest(predictions) or seal['lock']!=run.digest(DESIGN)
            or ref['results']['checks']['games']!=52 or not ref['results']['triggers']):
        raise ValueError('invalid pilot')
    elapsed = round(seal['forecast_s']+ref['outcome_s']+ref['audit_s'],3)
    size = 156 if elapsed<=21 else 104
    return dict(design=run.digest(DESIGN),pilot=run.digest(report),pilot_seconds=elapsed,
                deals=size, seeds=list(range(START,START+size)),timeout_s=375)


def cases(start,n):
    return [[(start+i,2+i%13,s) for s in (0,1)] for i in range(n)]


def execute(split,check):
    if split=='test':
        spec = protocol()
        if json.loads(LOCK.read_text())['definition']!=spec:
            raise ValueError('changed test plan')
        lock,start,n = LOCK,START,spec['deals']
    else:
        lock,start,n = DESIGN,PILOT,13
    pred,stamp,labels,report = paths(split)
    players = lead.players()
    schedule = cases(start,n)
    if not check:
        if any(p.exists() for p in paths(split)):
            raise FileExistsError('protected records')
        started = dmc.now()
        seconds = team.record(pred,schedule,lambda case:paired.forecast(case,players))
        run.write_json(stamp,dict(lock=run.digest(lock),forecasts=run.digest(pred),started=started,
                                  forecast_s=seconds,sealed=dmc.now()))
        print('sealed',split,run.digest(stamp),seconds,flush=True)
    seal = json.loads(stamp.read_text())
    if seal['lock']!=run.digest(lock) or seal['forecasts']!=run.digest(pred):
        raise ValueError('changed forecasts')
    forecasts = team.read_lines(pred)
    if not check:
        label_start = dmc.now()
        seconds = team.record(labels,schedule,lambda case:paired.labels(case,players))
        print('resolved both branches',seconds,flush=True)
    t = perf_counter()
    results = paired.summarize(schedule,forecasts,team.read_lines(labels),players)
    dmc.guard()
    core = dict(seal=run.digest(stamp),outcomes=run.digest(labels),results=results)
    if check:
        old = json.loads(report.read_text())
        if any(old[k]!=v for k,v in core.items()) or old['label_start']<seal['sealed']:
            raise ValueError('report mismatch')
    else:
        run.write_json(report,dict(**core, label_start=label_start, outcome_s=seconds,
            audit_s=round(perf_counter()-t,3), finished=dmc.now(), python=platform.python_version(),
            numpy=np.__version__))
    print(split,results['checks'])


if __name__=='__main__':
    dmc.guard()
    args = sys.argv[1:]
    spec = design()
    if args==['design']:
        if any(p.exists() for s in ('pilot','test') for p in paths(s)):
            raise FileExistsError('records already exist')
        run.write_json(DESIGN,dict(utc=dmc.now(),definition=spec))
        print(run.digest(DESIGN))
    elif json.loads(DESIGN.read_text())['definition']!=spec:
        raise ValueError('method changed')
    elif args==['freeze']:
        if any(p.exists() for p in paths('test')):
            raise FileExistsError('test already opened')
        spec = protocol()
        run.write_json(LOCK,dict(utc=dmc.now(),definition=spec))
        print(run.digest(LOCK),spec['deals'],spec['pilot_seconds'])
    elif len(args)==1 and args[0] in ('pilot','test'):
        execute(args[0],False)
    elif len(args)==2 and args[0]=='check' and args[1] in ('pilot','test'):
        execute(args[1],True)
    else:
        raise SystemExit('design | pilot | freeze | test | check <split>')
