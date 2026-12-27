"""V7 autonomous branch: a fixed V5 opponent and two disjoint paired schedules."""
import argparse
from datetime import datetime, timezone
import json
import platform
from time import perf_counter

from benchmarks.guandan import run
from engines.guandan import tempo
from research.guandan.initiative import FEATURES, Player
from .collect import HERE, SPLITS, check, deals
from .train import PARAM, MODEL, REPORT

PAIR = 'V7-V5'
PROTOCOL = HERE/'protocol.json'
FILES = [
    *run.SOURCES, 'engines/guandan/tempo.py', 'engines/guandan/structure.py',
    'engines/guandan/rerank.py', 'engines/guandan/endgame.py',
    'research/guandan/initiative.py',
    *['benchmarks/guandan/initiative/'+s for s in (
        'collect.py', 'train.py', 'match.py', 'smoke.jsonl', 'train.jsonl', 'validation.jsonl',
        'smoke.json', 'train.json', 'validation.json', 'model.json', 'training.json')],
]
PLAN = dict(rules='GD108-v1', splits={k:list(v) for k,v in SPLITS.items()},
            params=PARAM, pair=PAIR, sides=[0,1], level='2 + offset % 13',
            primary='development: both marginal 95% lower bounds > 0 net and > 0.5 heads',
            role='pilot is a sanity check only; no tuning or pooling',
            bootstrap=run.PLAN['bootstrap'])


def definition():
    return dict(plan=PLAN, sha256={p:run.digest(run.ROOT/p) for p in FILES})


def verify():
    if json.loads(PROTOCOL.read_text())['definition'] != definition():
        raise ValueError('input changed after freeze')
    model = json.loads(MODEL.read_text())
    if model['features'] != list(FEATURES) or json.loads(REPORT.read_text())['model_sha256'] != run.digest(MODEL):
        raise ValueError('model mismatch')
    return model


def event(obs, choice, evidence):
    base, active, pred = evidence
    return dict(step=len(obs.history), seat=obs.seat, friend=obs.leader == (obs.seat ^ 2),
                base=base, active=active, prediction=pred, choice=choice)


class Log:
    def __init__(self, model):
        self.player = Player(model)
        self.clear()

    def clear(self):
        self.events = []
        self.pre_head = 0

    def __call__(self, obs):
        action, proof = self.player.decide(obs)
        self.pre_head += int(not obs.order)
        if proof is not None:
            self.events.append(event(obs, action, proof))
        return action


def schedule(split):
    for seed, level in deals(split):
        for side in PLAN['sides']:
            yield PAIR, seed, level, side


def evaluate(case, actor):
    actor.clear()
    row = run.game(*case)
    row.update(pre_head=actor.pre_head, events=actor.events)
    return row


def summary(rows):
    stats = run.summarize(rows)[PAIR]
    events = [e for r in rows for e in r['events']]
    changed = [e for e in events if e['choice'] != e['base']]
    wins = [int(a['net']>0)+int(b['net']>0) for a,b in zip(rows[::2], rows[1::2], strict=True)]
    played = sum(r['decisions'][0] for r in rows)
    stats.update(games_won=sum(wins), both_loss_split_both_win=[wins.count(i) for i in range(3)],
                 actor_turns=played, pre_head=sum(r['pre_head'] for r in rows),
                 eligible=len(events), changes=len(changed),
                 fraction_eligible_changed=len(changed)/len(events) if events else 0.,
                 fraction_all_changed=len(changed)/played, games_changed=sum(
                     any(e['choice'] != e['base'] for e in r['events']) for r in rows),
                 by_leader={role:dict(eligible=sum(e['friend']==friendly for e in events),
                                 pass_to_take=sum(e['friend']==friendly and e['base']==0 for e in changed),
                                 take_to_pass=sum(e['friend']==friendly and e['choice']==0 for e in changed))
                            for friendly, role in ((True,'partner'), (False,'opponent'))})
    stats['meets_both_bounds'] = stats['net']['ci95'][0] > 0 and stats['win']['ci95'][0] > .5
    return stats


def audit(row, case, actor, full=False):
    if full:
        result = evaluate(case, actor)
    else:
        result = run.game(*case, replay=row['moves'])
        seen = set()
        for e in row['events']:
            step = e['step']
            if (step in seen or row['moves'][step] != e['choice'] or e['seat']%2 != row['side']
                    or e['base'] not in (0,e['active']) or e['choice'] not in (0,e['active'])):
                raise ValueError('bad decision trace')
            seen.add(step)
    if any(row[k] != result[k] for k in result.keys()-{'policy_ns'}):
        raise ValueError(f'game mismatch {case}')
    if len(row['policy_ns']) != 2 or min(row['policy_ns']) <= 0:
        raise ValueError('missing timings')


def play(split, command):
    trace, report = HERE/f'{split}.jsonl', HERE/f'{split}.json'
    actor = Log(verify())
    run.PLAYERS.update(V7=actor, V5=tempo.choose)
    if command == 'run':
        if split == 'development' and not (HERE/'pilot.json').exists():
            raise ValueError('pilot required')
        if trace.exists() or report.exists():
            raise FileExistsError('protected results')
        started = datetime.now(timezone.utc).isoformat()
        start = perf_counter()
        # Keep adjacent assignments in one durable checkpoint per deal.
        with trace.open('x') as output:
            for i, (seed, level) in enumerate(deals(split), 1):
                check()
                pair = [evaluate((PAIR,seed,level,side), actor) for side in PLAN['sides']]
                for row in pair:
                    print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=output)
                output.flush()
                if i%130 == 0:
                    print(split, i, 'deals', round(perf_counter()-start, 3), flush=True)
        wall = perf_counter()-start
        rows = [json.loads(s) for s in trace.read_text().splitlines()]
        stats = summary(rows)
        run.write_json(report, dict(started=started, python=platform.python_version(),
                                    platform=platform.machine(), wall_s=round(wall,3),
                                    digest=run.digest(trace), stats=stats))
        print(json.dumps(stats, indent=2))
        return
    declared = json.loads(report.read_text())
    if declared['digest'] != run.digest(trace):
        raise ValueError('trace changed')
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    for case, row in zip(schedule(split), rows, strict=True):
        check()
        audit(row, case, actor, full=command == 'rerun')
    if summary(rows) != declared['stats']:
        raise ValueError('summary mismatch')
    print(command, split, len(rows), 'games matched')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['freeze', 'run', 'check', 'rerun'])
    ap.add_argument('split', nargs='?', choices=['pilot', 'development'])
    args = ap.parse_args()
    check()
    if args.command == 'freeze':
        if any((HERE/f'{split}.jsonl').exists() for split in ('pilot', 'development')):
            raise FileExistsError('results exist')
        run.write_json(PROTOCOL, dict(utc=datetime.now(timezone.utc).isoformat(), definition=definition()))
    else:
        for split in ([args.split] if args.split else ['pilot','development']):
            play(split, args.command)
