"""Paired development test of an equal-length, high-reply gate."""
from collections import Counter
import json
from pathlib import Path
import platform
from random import Random
import sys
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.lead import match as prior
from benchmarks.guandan.dmc import match as dmc
from engines.guandan.search import LeadSearch
from projects.guandan.cards import legal
from projects.guandan.game import deal
from research.guandan import lead, regain

HERE = Path(__file__).resolve().parent
LOCK = HERE/'protocol.json'
JOBS = {'pilot': [85800001, 13], 'dev': [85810001, 520]}
PAIRS = ['V7-DanZero', 'Regain-DanZero']


def definition():
    spec = prior.definition()
    if (run.digest(prior.LOCK) != '257f7f520c6ba705e8bbfcf435f716472e97cf654e809dcf15aeae1072a4b947'
            or spec != json.loads(prior.LOCK.read_text())['lock']['definition']):
        raise ValueError('Lead or frozen dependencies changed')
    for path in (Path(__file__), Path(regain.__file__), prior.LOCK):
        spec['sources'][str(path.resolve().relative_to(run.ROOT))] = run.digest(path)
    spec.update(jobs=JOBS, pairs=PAIRS, reply=regain.PARAMS,
                rule='Only accept frozen Lead proposal at equal matched free-hand cost '
                     'if a legal same-kind high reply becomes available, without spending reserves.',
                endpoints='Regain minus V7 against same DMC. Require lower 95% net > 0 '
                          'and lower 95% head >= 0. Development only.')
    return spec


def paths(split):
    return HERE/f'{split}.jsonl', HERE/f'{split}.json'


def plan(split):
    first, n = JOBS[split]
    for i in range(n):
        yield [(p, first+i, 2+i%13, s) for p in PAIRS for s in (0, 1)]


def lock():
    data, report = paths('pilot')
    pilot = json.loads(report.read_text())
    checks = pilot['result']['checks']
    if (pilot['definition'] != definition() or pilot['trace'] != run.digest(data)
            or checks['games'] != JOBS['pilot'][1]*4
            or not all(checks[k] > 0 for k in ('swaps', 'improved', 'reply_checks', 'cost_checks'))):
        raise ValueError('pilot evidence incomplete')
    return dict(definition=pilot['definition'], pilot=run.digest(report))


class Candidate:
    def __init__(self, v7):
        self.v7 = v7
        self.events = []

    def __call__(self, obs):
        action, event = regain.choose(obs, self.v7(obs))
        if event:
            self.events.append(dict(step=len(obs.history), seat=obs.seat, **event))
        return action


def pilot_check(obs, e, checks):
    _, free, costs = lead.partition(obs, e['base'])
    if len(free) <= 12:
        search = LeadSearch(tuple(free), obs.level)
        for i, n in costs.items():
            if search.after(tuple(free), obs.moves[i].cards) != n:
                raise ValueError('wrong free-hand cost')
            checks['cost_checks'] += 1
    if 'reply' not in e:
        return
    for i, saved in [(e['base'], e['before']), (e['proposal'], e['reply'])]:
        # Regenerate actions on the residual faces instead of filtering the
        # pre-lead action list as the live policy does.
        m = obs.moves[i]
        left = list(free)
        for card in m.cards:
            left.remove(card)
        good = [g for g in legal(tuple(left), obs.level, m)
                if g.kind == m.kind and g.strength(obs.level)[1] >= 14
                and g.strength(obs.level)[1] - m.strength(obs.level)[1] >= 2]
        if bool(good) != (saved is not None) or (good and obs.moves[saved] not in good):
            raise ValueError('high reply mismatch')
        checks['reply_checks'] += 1


def verify(row, case, players, checks, pilot):
    ref = run.game(*case, replay=row['moves'])
    if any(ref[k] != row[k] for k in ref if k != 'policy_ns') or min(row['policy_ns']) <= 0:
        raise ValueError('referee replay mismatch')
    pair, seed, level, side = case
    v7, dz = players
    state = deal(seed, level)
    events, rng = [], Random(2886)
    for step, idx in enumerate(row['moves']):
        obs = state.observe()
        if obs.seat % 2 != side:
            action = dz(obs)
        else:
            base = action = v7(obs)
            if pair == PAIRS[1]:
                action, e = regain.choose(obs, base)
                if not obs.order and obs.target is None:
                    checks['pre_head_leads'] += 1
                    if pilot:
                        alt = dmc.permute(state, rng)
                        if (alt.observe() != obs
                                or regain.choose(alt.observe(), v7(alt.observe())) != (action, e)):
                            raise ValueError('private cards affected the choice')
                        checks['swaps'] += int(alt.hands != state.hands)
                if e:
                    events.append(dict(step=step, seat=obs.seat, **e))
                    checks[e['reason']] += 1
                    if pilot:
                        pilot_check(obs, e, checks)
                if action != base:
                    if (obs.order or obs.target is not None or e['base_after'] is None
                            or e['base_after'] != e['after'] or e['before'] is not None
                            or e['reply'] is None or e['proposal'] != action):
                        raise ValueError('change outside the single filter')
        if action != idx:
            raise ValueError(f'policy mismatch {case} {step}')
        state = state.play(idx)
    if events != row['leads'] or state.turn is not None:
        raise ValueError('event mismatch')
    checks.update(games=1, actions=len(row['moves']))


def audit(split):
    trace, _ = paths(split)
    players = prior.players()
    checks, coverage, samples = Counter(), Counter(), {}
    ns, turns, groups = Counter(), Counter(), []
    for line, cases in zip(trace.read_text().splitlines(), plan(split), strict=True):
        dmc.guard()
        rows = json.loads(line)
        for row, case in zip(rows, cases, strict=True):
            verify(row, case, players, checks, split == 'pilot')
            for j, p in enumerate(case[0].split('-')):
                ns[p] += row['policy_ns'][j]
                turns[p] += row['decisions'][j]
        for a, b in zip(rows[:2], rows[2:], strict=True):
            prior.contrast(a, b, coverage, samples)
        group = []
        for pair in (rows[:2], rows[2:]):
            group.extend([sum(r['net'] for r in pair), sum(r['net'] > 0 for r in pair)])
        group.extend([group[2]-group[0], group[3]-group[1]])
        groups.append(tuple(group))
    data = prior.intervals(groups)
    stats = {p: dict(net=data[2*i], win=data[2*i+1], total_net=sum(g[2*i] for g in groups),
                     wins=sum(g[2*i+1] for g in groups))
             for i, p in enumerate([*PAIRS, 'difference'])}
    return dict(deals=len(groups), stats=stats, checks=dict(checks),
                usec={p:round(ns[p]/turns[p]/1000, 3) for p in ns},
                coverage=dict(coverage), samples=samples)


def execute(split, check=False):
    spec = definition()
    trace, output = paths(split)
    if split == 'dev' and json.loads(LOCK.read_text())['lock'] != lock():
        raise ValueError('definition changed')
    if check:
        report = json.loads(output.read_text())
        if (spec != report['definition'] or run.digest(trace) != report['trace']
                or audit(split) != report['result']):
            raise ValueError('summary mismatch')
        print('verified', split, report['result']['checks'])
        return
    if output.exists():
        raise FileExistsError(output)
    v7, dz = prior.players()
    agent = Candidate(v7)
    run.PLAYERS['Regain'] = agent
    start, started = perf_counter(), dmc.now()
    with trace.open('x') as out:
        for i, cases in enumerate(plan(split), 1):
            dmc.guard()
            rows = []
            for case in cases:
                agent.events = []
                row = run.game(*case)
                row['leads'] = agent.events
                rows.append(row)
            print(json.dumps(rows, separators=(',', ':'), allow_nan=False), file=out, flush=True)
            if i%52 == 0:
                print(i, 'deals', round(perf_counter()-start, 3), flush=True)
    wall = perf_counter()-start
    print('replay', split, round(wall, 3), flush=True)
    begin = perf_counter()
    result = audit(split)
    if definition() != spec:
        raise ValueError('inputs changed')
    run.write_json(output, dict(started=started, wall_s=round(wall, 3), replay_s=round(perf_counter()-begin, 3),
                   definition=spec, trace=run.digest(trace), result=result, python=platform.python_version(),
                   numpy=dz.np.__version__, machine=platform.machine(),
                   protocol=run.digest(LOCK) if split == 'dev' else None))
    print(result['checks'], result['coverage'], result['stats'])


if __name__ == '__main__':
    dmc.guard()
    if sys.argv[1:] == ['freeze']:
        if any(p.exists() for p in paths('dev')):
            raise FileExistsError('already started')
        run.write_json(LOCK, dict(utc=dmc.now(), lock=lock()))
        print(run.digest(LOCK))
    elif len(sys.argv) == 2 and sys.argv[1] in JOBS:
        execute(sys.argv[1])
    elif len(sys.argv) == 3 and sys.argv[1] == 'check' and sys.argv[2] in JOBS:
        execute(sys.argv[2], True)
    else:
        raise SystemExit('pilot, freeze, dev, check pilot or check dev')
