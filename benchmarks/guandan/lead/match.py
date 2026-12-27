"""Paired development experiment. Four games per deal, no reuse of test seeds."""
from collections import Counter
import json
from pathlib import Path
import platform
from random import Random
import sys
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.takeover.report import intervals
from engines.guandan.search import LeadSearch
from projects.guandan.cards import show
from projects.guandan.game import deal
from research.guandan import lead

HERE = Path(__file__).resolve().parent
LOCK = HERE / 'protocol.json'
JOBS = {'pilot': [85700001, 13], 'dev': [85710001, 260]}
PAIRS = ['V7-DanZero', 'Lead-DanZero']


def definition():
    ref = dmc.identity()
    extra = [Path(__file__), Path(lead.__file__), Path(dmc.__file__),
             run.ROOT/'benchmarks/guandan/takeover/report.py',
             run.ROOT/'benchmarks/guandan/takeover/arena.py']
    return dict(rules='GD108-v1', jobs=JOBS, pairs=PAIRS, sides=[0, 1],
                level='2 + offset % 13', params=lead.PARAMS, role='development only',
                endpoints='Lead minus frozen V7 against common DMC: signed levels and head rate',
                resampling=run.PLAN['bootstrap'], sources=ref['sources'] | {
                    str(p.resolve().relative_to(run.ROOT)): run.digest(p) for p in extra},
                danzero=ref['danzero'])


def plan(split):
    start, count = JOBS[split]
    for i in range(count):
        yield [(pair, start+i, 2+i%13, side) for pair in PAIRS for side in (0, 1)]


def paths(split):
    return HERE/f'{split}.jsonl', HERE/f'{split}.json'


def lock():
    trace, path = paths('pilot')
    pilot = json.loads(path.read_text())
    spec = definition()
    if (pilot['definition'] != spec or pilot['sha256'] != run.digest(trace)
            or pilot['checks']['games'] != 4*JOBS['pilot'][1]
            or min(pilot['checks'][k] for k in ('private_swaps', 'exact_checks', 'changes')) < 1):
        raise ValueError('pilot not verified')
    return dict(definition=spec, pilot=run.digest(path))


class Candidate:
    def __init__(self, player):
        self.player = player
        self.events = []

    def __call__(self, obs):
        index, event = lead.choose(obs, self.player(obs))
        if event:
            self.events.append(dict(step=len(obs.history), seat=obs.seat, **event))
        return index


def players():
    original, dz = dmc.setup()
    v7 = original.player
    run.PLAYERS.update(V7=v7, Lead=Candidate(v7))
    return v7, dz


def play(case):
    agent = run.PLAYERS['Lead']
    agent.events = []
    row = run.game(*case)
    row['leads'] = agent.events
    return row


def verify_game(row, case, models, checks, pilot):
    ref = run.game(*case, replay=row['moves'])
    if any(row[k] != ref[k] for k in ref if k != 'policy_ns') or min(row['policy_ns']) <= 0:
        raise ValueError(f'referee mismatch {case}')
    v7, dz = models
    pair, seed, level, side = case
    state, rng = deal(seed, level), Random(9163)
    events = []
    for step, action in enumerate(row['moves']):
        obs = state.observe()
        if obs.seat % 2 != side:
            chosen = dz(obs)
        else:
            base = chosen = v7(obs)
            if pair == PAIRS[1]:
                chosen, event = lead.choose(obs, base)
                if not obs.order and obs.target is None:
                    checks['pre_head_leads'] += 1
                    if pilot:
                        clone = dmc.permute(state, rng)
                        alt = clone.observe()
                        if alt != obs or lead.choose(alt, v7(alt)) != (chosen, event):
                            raise ValueError('private hand dependence')
                        checks['private_swaps'] += int(state.hands != clone.hands)
                if event:
                    if obs.order or obs.target is not None or not obs.moves[chosen].cards:
                        raise ValueError('changed outside permitted lead')
                    checks['evaluated'] += 1
                    checks['changes'] += int(chosen != base)
                    events.append(dict(step=step, seat=obs.seat, **event))
                    if pilot and event['free'] <= 12:
                        _, free, costs = lead.partition(obs, base)
                        search = LeadSearch(tuple(free), level)
                        for idx, cost in costs.items():
                            if search.after(tuple(free), obs.moves[idx].cards) != cost:
                                raise ValueError('partition differs from exact suit-level search')
                            checks['exact_checks'] += 1
        if action != chosen:
            raise ValueError(f'decision mismatch {case} step {step}')
        state = state.play(action)
    if state.turn is not None or row['leads'] != events:
        raise ValueError('unfinished game or intervention mismatch')
    checks['games'] += 1
    checks['actions'] += len(row['moves'])


def example(base, candidate, event):
    state = deal(base['seed'], base['level'])
    k = event['step']
    for index in base['moves'][:k]:
        state = state.play(index)
    obs = state.observe()
    def describe(i):
        return dmc.decision(obs.moves[i])
    return dict(seed=base['seed'], level=base['level'], side=base['side'], event=event,
                hand=show(obs.hand), counts=list(obs.counts), baseline=describe(event['base']),
                candidate=describe(event['choice']), net=[base['net'], candidate['net']])


def contrast(base, candidate, counts, samples):
    changed = [e for e in candidate['leads'] if e['choice'] != e['base']]
    if not changed:
        if candidate['moves'] != base['moves']:
            raise ValueError('unexplained divergence')
        return
    event = changed[0]
    k = event['step']
    if base['moves'][:k] != candidate['moves'][:k] or base['moves'][k] != event['base']:
        raise ValueError('first change mismatch')
    delta = candidate['net']-base['net']
    label = 'positive' if delta > 0 else 'negative' if delta < 0 else 'flat'
    counts['changed_games'] += 1
    counts[label] += 1
    counts['loss_to_win'] += int(base['net'] < 0 < candidate['net'])
    counts['win_to_loss'] += int(base['net'] > 0 > candidate['net'])
    counts['base_losses_touched'] += int(base['net'] < 0)
    if label != 'flat' and label not in samples:
        samples[label] = example(base, candidate, event)


def audit(split):
    trace, _ = paths(split)
    models = players()
    counts, checks, samples = Counter(), Counter(), {}
    groups, totals, ns, decisions = [], Counter(), Counter(), Counter()
    for line, cases in zip(trace.read_text().splitlines(), plan(split), strict=True):
        dmc.guard()
        rows = json.loads(line)
        for row, case in zip(rows, cases, strict=True):
            verify_game(row, case, models, checks, split == 'pilot')
            for i, player in enumerate(row['pair'].split('-')):
                ns[player] += row['policy_ns'][i]
                decisions[player] += row['decisions'][i]
        for a, b in zip(rows[:2], rows[2:], strict=True):
            contrast(a, b, counts, samples)
        group = []
        for i, pair in enumerate(PAIRS):
            scores = [r['net'] for r in rows[i*2:i*2+2]]
            group.extend([sum(scores), sum(v > 0 for v in scores)])
            totals[pair] += sum(scores)
        group.extend([group[2]-group[0], group[3]-group[1]])
        groups.append(tuple(group))
    data = intervals(groups)
    tables = {name: dict(net=data[2*i], win=data[2*i+1],
                         total_net=sum(g[2*i] for g in groups), wins=sum(g[2*i+1] for g in groups))
              for i,name in enumerate([*PAIRS, 'Lead_minus_V7'])}
    return dict(deals=len(groups), checks=dict(checks), coverage=dict(counts), samples=samples,
                stats=tables, usec={p:round(ns[p]/decisions[p]/1000, 3) for p in ns})


def execute(split, check_only):
    dmc.guard()
    spec = definition()
    if split == 'dev' and lock() != json.loads(LOCK.read_text())['lock']:
        raise ValueError('changed after freeze')
    trace, output = paths(split)
    if check_only:
        report = json.loads(output.read_text())
        if report['sha256'] != run.digest(trace) or report['definition'] != spec or report['result'] != audit(split):
            raise ValueError('audit failed')
        print('verified', split, report['result']['checks'])
        return
    if output.exists():
        raise FileExistsError(output)
    _, dz = players()
    start, started = perf_counter(), dmc.now()
    with trace.open('x') as out:
        for i, cases in enumerate(plan(split), 1):
            dmc.guard()
            rows = [play(c) for c in cases]
            print(json.dumps(rows, separators=(',', ':'), allow_nan=False), file=out, flush=True)
            if i%26 == 0:
                print(i, 'deals', round(perf_counter()-start, 3), flush=True)
    elapsed = perf_counter()-start
    print('replaying', split, round(elapsed, 3), flush=True)
    before = perf_counter()
    result = audit(split)
    if spec != definition():
        raise ValueError('input changed')
    report = dict(started=started, wall_s=round(elapsed, 3), replay_s=round(perf_counter()-before, 3),
                  sha256=run.digest(trace), definition=spec, result=result, checks=result['checks'],
                  python=platform.python_version(), numpy=dz.np.__version__, machine=platform.machine(),
                  protocol=run.digest(LOCK) if split == 'dev' else None)
    run.write_json(output, report)
    print(result['checks'], result['coverage'], result['stats'])


if __name__ == '__main__':
    dmc.guard()
    if sys.argv[1:] == ['freeze']:
        if any(p.exists() for p in paths('dev')):
            raise FileExistsError('already started')
        run.write_json(LOCK, dict(utc=dmc.now(), lock=lock()))
        print('locked', run.digest(LOCK))
    elif len(sys.argv) == 2 and sys.argv[1] in JOBS:
        execute(sys.argv[1], False)
    elif len(sys.argv) == 3 and sys.argv[1] == 'check' and sys.argv[2] in JOBS:
        execute(sys.argv[2], True)
    else:
        raise SystemExit('pilot, freeze, dev, check pilot or check dev')
