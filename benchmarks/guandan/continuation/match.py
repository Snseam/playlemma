"""Three policies, same DMC, six games per deal. Development only."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.lead import match as lead
from projects.guandan.game import deal
from research.guandan import continuation, regain
from . import pilot

HERE = pilot.HERE
LOCK, TRACE, REPORT = [HERE/p for p in ('protocol.json', 'dev.jsonl', 'dev.json')]
NAMES = ['V7', 'Regain', 'Keep']
FIRST, COUNT = 85910001, 260


def definition():
    previous = json.loads(pilot.REPORT.read_text())
    if (not previous['result']['proceed'] or previous['trace'] != run.digest(pilot.TRACE)
            or previous['inputs'] != pilot.inputs()):
        raise ValueError('pilot gate failed')
    return dict(pilot=run.digest(pilot.REPORT), source=run.digest(Path(__file__)),
                rules='GD108-v1', role='development', first=FIRST, deals=COUNT, levels='2 + offset % 13',
                players=NAMES, opponent='DanZero DMC', sides=[0,1], bootstrap=run.PLAN['bootstrap'],
                primary='Keep minus V7, net and head', secondary='Keep minus Regain',
                retake='same seat played a qualifying high reply, then led the next trick')


def schedule():
    for i in range(COUNT):
        yield [(name+'-DanZero', FIRST+i, 2+i%13, side) for name in NAMES for side in (0,1)]


class Actor:
    def __init__(self, v7, choose):
        self.v7, self.choose = v7, choose
        self.events = []

    def __call__(self, obs):
        action, e = self.choose(obs, self.v7(obs))
        if e:
            self.events.append(dict(step=len(obs.history), seat=obs.seat, **e))
        return action


def setup():
    v7, dz = lead.players()
    run.PLAYERS.update(Regain=Actor(v7, regain.choose), Keep=Actor(v7, continuation.choose))
    return dz


def play(case):
    actor = run.PLAYERS[case[0].split('-')[0]]
    if isinstance(actor, Actor):
        actor.events = []
    row = run.game(*case)
    row['leads'] = getattr(actor, 'events', [])
    return row


def verify(row, case, checks, rates):
    replay = play(case)
    if any(row[k] != replay[k] for k in replay if k != 'policy_ns') or min(row['policy_ns']) <= 0:
        raise ValueError('policy rerun mismatch')
    state = deal(case[1], case[2])
    events = {e['step']:e for e in row['leads']}
    active = None
    for step, idx in enumerate(row['moves']):
        obs = state.observe()
        move = obs.moves[idx]
        if obs.target is None:
            if active is not None:
                seat, replies, played = active
                if played and obs.seat == seat:
                    rates['retaken'] += 1
                active = None
            if not obs.order and obs.seat%2 == case[3]:
                checks['leads'] += 1
        if active is not None:
            seat, replies, played = active
            if obs.seat == seat and move in replies:
                if not played:
                    rates['played'] += 1
                active = seat, replies, True
        if step in events:
            e = events[step]
            if obs.order or obs.target is not None or e['seat'] != obs.seat or idx != e['choice']:
                raise ValueError('illegal intervention')
            checks[e['reason']] += 1
            if idx != e['base']:
                if e['after'] != e['base_after'] or e['before'] is not None:
                    raise ValueError('not a Regain intervention')
                if case[0].startswith('Keep'):
                    if not e['valid'] or e['valid'] != [i for i,n in e['replies'] if n == e['after']-1]:
                        raise ValueError('missing decomposition certificate')
                    ids = e['valid']
                else:
                    replies = continuation.candidates(obs, e)
                    if replies is None:
                        rates['unclassified'] += 1
                        replies = []
                    ids = [i for i,_ in replies]
                rates['changes'] += 1
                active = (obs.seat, {obs.moves[i] for i in ids}, False)
        state = state.play(idx)
    if state.turn is not None or list(state.order) != row['order'] or state.scores[case[3]] != row['net']:
        raise ValueError('referee mismatch')
    checks.update(games=1, actions=len(row['moves']))


def audit():
    setup()
    checks = {p: Counter() for p in NAMES}
    rates = {p: Counter() for p in NAMES}
    groups, coverage, samples, ns, turns = [], Counter(), {}, Counter(), Counter()
    for line, cases in zip(TRACE.read_text().splitlines(), schedule(), strict=True):
        dmc.guard()
        rows = json.loads(line)
        for row, case in zip(rows, cases, strict=True):
            name, opp = case[0].split('-')
            verify(row, case, checks[name], rates[name])
            for j,p in enumerate((name,opp)):
                ns[p] += row['policy_ns'][j]
                turns[p] += row['decisions'][j]
        for a,b in zip(rows[:2], rows[4:], strict=True):
            lead.contrast(a, b, coverage, samples)
        values = []
        for i in (0,2,4):
            scores = [r['net'] for r in rows[i:i+2]]
            values.extend([sum(scores), sum(v>0 for v in scores)])
        values.extend([values[4]-values[0], values[5]-values[1], values[4]-values[2], values[5]-values[3]])
        groups.append(tuple(values))
    data = lead.intervals(groups)
    names = [*NAMES, 'Keep_minus_V7', 'Keep_minus_Regain']
    stats = {p: dict(net=data[2*i], win=data[2*i+1], total_net=sum(g[2*i] for g in groups),
                     heads=sum(g[2*i+1] for g in groups)) for i,p in enumerate(names)}
    return dict(stats=stats, checks=checks, rates=rates, coverage=coverage, samples=samples,
                usec={p:round(ns[p]/turns[p]/1000, 3) for p in ns})


def main(command):
    dmc.guard()
    spec = definition()
    if command == 'freeze':
        if TRACE.exists() or REPORT.exists():
            raise FileExistsError('results already exist')
        run.write_json(LOCK, dict(utc=dmc.now(), definition=spec))
        print(run.digest(LOCK))
        return
    if json.loads(LOCK.read_text())['definition'] != spec:
        raise ValueError('freeze changed')
    if command == 'check':
        old = json.loads(REPORT.read_text())
        if (old['protocol'] != run.digest(LOCK) or old['trace'] != run.digest(TRACE)
                or old['result'] != audit()):
            raise ValueError('report changed')
        print('verified', COUNT*6)
        return
    if command != 'run' or REPORT.exists():
        raise ValueError('expected a fresh run')
    dz = setup()
    start, started = perf_counter(), dmc.now()
    with TRACE.open('x') as out:
        for i, cases in enumerate(schedule(), 1):
            dmc.guard()
            print(json.dumps([play(c) for c in cases], separators=(',', ':'), allow_nan=False),
                  file=out, flush=True)
            if i%52 == 0:
                print(i, 'deals', round(perf_counter()-start, 3), flush=True)
    wall = perf_counter()-start
    begin = perf_counter()
    result = audit()
    if definition() != spec:
        raise ValueError('source changed')
    run.write_json(REPORT, dict(started=started, wall_s=round(wall,3), replay_s=round(perf_counter()-begin,3),
                   result=result, trace=run.digest(TRACE), protocol=run.digest(LOCK),
                   python=platform.python_version(), numpy=dz.np.__version__, machine=platform.machine()))
    print(result['stats'], result['rates'])


if __name__ == '__main__':
    main(sys.argv[1])
