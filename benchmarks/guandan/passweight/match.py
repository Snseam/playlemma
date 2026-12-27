"""Paired diagnosis of public pass-history weighting. No new player or opponent weights."""
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.knownopp import match as previous
from benchmarks.guandan.lead import match as lead
from benchmarks.guandan.teamlead import match as team
from . import paired

HERE = Path(__file__).resolve().parent
LOCK = HERE/'protocol.json'
JOBS = dict(pilot=[86400001,13],test=[86410001,195])


def design():
    if (run.digest(previous.DESIGN)!='bcd3b8818b3969cc55533f72e735224aded6f39d35397f9dac3df28fe1694732'
            or previous.design()!=json.loads(previous.DESIGN.read_text())['definition']):
        raise ValueError('changed upstream rules or policies')
    return dict(upstream=run.digest(previous.DESIGN),opponent=dmc.identity()['danzero'],
                runner=run.digest(Path(__file__)),paired=run.digest(Path(paired.__file__)),jobs=JOBS,
                seeds=list(range(86410001,86410196)),timeouts_s=dict(pilot=55,test=315,reserve=125),
                rules='GD108-v1, 2+offset%13, sides 0 and 1, versus DanZero DMC',
                simulation='first pre-head V7/Keep lead disagreement, six public worlds, all V7 to end',
                history='last six opponent passes over nonbomb held by our team before comparison; '
                        'count h with a legal nonbomb reply at that time in each simulated world',
                weights='2**(3-min(h,3)), all positive, normalize. Uniform when no evidence, '
                        'weights all equal or (sum w)**2/sum(w**2) < 3',
                choice='alternative iff predicted signed team level difference strictly positive',
                primary='test, all triggers: weighted minus uniform MSE, upper 95% bound < 0',
                secondary='ESS and fallback, action changes, direction, full scores incl unchanged, timing',
                bootstrap='4000 multinomial whole deal draws seed 12341, percentile, preserve both sides, '
                          'recompute denominator per trigger; skip empty MSE draws only')


def paths(split):
    return [HERE/(split+s) for s in ('.predictions.jsonl','.seal.json','.outcomes.jsonl','.json')]


def pilot_digest():
    pred,stamp,outcomes,report = paths('pilot')
    ref = json.loads(report.read_text())
    seal = json.loads(stamp.read_text())
    if (ref['seal']!=run.digest(stamp) or ref['outcomes']!=run.digest(outcomes)
            or seal['lock']!=run.digest(LOCK) or seal['forecasts']!=run.digest(pred)
            or ref['results']['checks']['games']!=52 or not ref['results']['triggers']):
        raise ValueError('pilot mismatch')
    return run.digest(report)


def execute(split,check):
    start,n = JOBS[split]
    pilot = pilot_digest() if split=='test' else None
    pred,stamp,labels,report = paths(split)
    players = lead.players()
    schedule = previous.cases(start,n)
    if not check:
        if any(p.exists() for p in paths(split)):
            raise FileExistsError('protected records')
        started = dmc.now()
        seconds = team.record(pred,schedule,lambda case:paired.forecast(case,players))
        run.write_json(stamp,dict(lock=run.digest(LOCK),pilot=pilot,forecasts=run.digest(pred),started=started,
                                  forecast_s=seconds,sealed=dmc.now()))
        print('sealed',split,run.digest(stamp),seconds,flush=True)
    seal = json.loads(stamp.read_text())
    if seal['pilot']!=pilot or seal['lock']!=run.digest(LOCK) or seal['forecasts']!=run.digest(pred):
        raise ValueError('changed forecasts')
    forecasts = team.read_lines(pred)
    if not check:
        label_start = dmc.now()
        seconds = team.record(labels,schedule,lambda case:previous.paired.labels(case,players))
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
    if args==['freeze']:
        if any(p.exists() for s in ('pilot','test') for p in paths(s)):
            raise FileExistsError('records already exist')
        run.write_json(LOCK,dict(utc=dmc.now(),definition=spec))
        print(run.digest(LOCK))
    elif json.loads(LOCK.read_text())['definition']!=spec:
        raise ValueError('method changed')
    elif len(args)==1 and args[0] in ('pilot','test'):
        execute(args[0],False)
    elif len(args)==2 and args[0]=='check' and args[1] in ('pilot','test'):
        execute(args[1],True)
    else:
        raise SystemExit('freeze | pilot | test | check <split>')
