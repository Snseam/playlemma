"""One preregistered paired evaluation, with cached deterministic base inferences."""
import argparse
import json
import os
import platform
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.frontier.external import DanLM, DanZero, FILES
from research.guandan.belief import decision

HERE = Path(__file__).resolve().parent
PLAN = {
    "rules": "GD108-v1", "level": "2 + offset % 13", "assignment": [0, 1],
    "dev": [85100001, 85100195], "train": [85200001, 85200260],
    "validation": [85210001, 85210065],
    "pairs": {"V6-DanZero": [85300001, 156], "V6-DanLM": [85310001, 520]},
    "success_per_pair": "paired 95% marginal lower bounds >0 net points and >0.5 team first",
    "inference": "DanLM v1 public Q + residual hand prior + same-sample search + duel guard",
    "bootstrap": run.PLAN["bootstrap"],
}
SOURCES = [*run.SOURCES, 'engines/guandan/endgame.py', 'benchmarks/guandan/frontier/external.py',
           *['research/guandan/'+name+'.py' for name in ('allocation', 'belief', 'guard', 'prefix')],
           *['benchmarks/guandan/belief/'+name for name in ('collect.py', 'examples.py', 'train.py',
              'training.json', 'train.jsonl', 'validation.jsonl', 'ranker.json', 'match.py')]]


def protocol():
    return dict(plan=PLAN, hashes={n: run.digest(run.ROOT/n) for n in SOURCES},
                checkpoints={n: list(v) for n, v in FILES.items() if n.startswith(('dz/', 'lm/'))})


def schedule(pair):
    first, count = PLAN['pairs'][pair]
    for i in range(count):
        for side in (0, 1):
            yield pair, first+i, 2+i%13, side


def initialize(pair, cached=True):
    base = DanLM()
    events = []

    def forward(obs):
        return base.forward(*base.inputs(obs))

    # Pure function keyed by ALL public action inputs, reset after each pair.
    # No seed, opponent hands, other-game results or future path enter a player.
    predict = lru_cache(maxsize=256 if cached else 0)(forward)

    def player(obs):
        if len(obs.moves) == 1:
            return 0
        q = predict(obs)
        action, details = decision(base, obs, q)
        proposal = int(q.argmax())
        if details or proposal != action:
            events.append(dict(step=len(obs.history), seat=obs.seat, proposal=proposal,
                               action=action, search=details))
        return action
    run.PLAYERS.update(V6=player, DanLM=lambda obs: int(predict(obs).argmax()) if len(obs.moves)>1 else 0)
    if pair.endswith("DanZero"):
        run.PLAYERS["DanZero"] = DanZero()
    return events, predict


def audit(case, row, rerun=False):
    actual = run.game(*case, replay=None if rerun else row['moves'])
    if any(actual[k] != row[k] for k in actual.keys() - {'policy_ns'}):
        raise ValueError(f'failed replay {case}')
    if len(row['policy_ns']) != 2 or min(row['policy_ns']) <= 0:
        raise ValueError('missing timings')
    for event in row['events']:
        if row['moves'][event['step']] != event['action'] or event['seat'] % 2 != row['side']:
            raise ValueError('intervention log mismatch')


def summary(rows, pair):
    stats = run.summarize(rows)[pair]
    events = [e for row in rows for e in row['events']]
    stats['search_calls'] = sum(e['search'] is not None for e in events)
    stats['search_changes'] = sum(e['search'] is not None and e['action'] != e['proposal'] for e in events)
    stats['duel_changes'] = sum(e['search'] is None for e in events)
    counts = [int(a['net']>0)+int(b['net']>0) for a,b in zip(rows[::2], rows[1::2], strict=True)]
    stats['loss_both_split_win_both'] = [counts.count(i) for i in range(3)]
    stats['pass'] = stats['win']['ci95'][0] > .5 and stats['net']['ci95'][0] > 0
    return stats


def play(pair, command):
    trace = HERE/f'{pair}.jsonl'
    report = HERE/f'{pair}.json'
    if command != 'check':
        events, predict = initialize(pair, cached=command=='run')
    if command == 'run':
        if report.exists():
            raise FileExistsError('protected')
        rows = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        cases = list(schedule(pair))
        for i, row in enumerate(rows):
            audit(cases[i], row)
        if rows and len(rows) % 2:
            raise ValueError('partial pair')
        start = perf_counter()
        with trace.open('a') as out:
            for j in range(len(rows), len(cases), 2):
                marker = os.getenv('GD_STOP')
                if marker and Path(marker).exists():
                    raise SystemExit('campaign stopped')
                predict.cache_clear()
                for case in cases[j:j+2]:
                    events.clear()
                    row = run.game(*case)
                    row['events'] = events.copy()
                    rows.append(row)
                for row in rows[-2:]:
                    print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=out)
                out.flush()
                if len(rows) % 52 == 0:
                    print(pair, len(rows)//2, 'deals', round(perf_counter()-start, 2), flush=True)
        stats = summary(rows, pair)
        run.write_json(report, dict(utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                                   machine=platform.machine(), last_segment_s=round(perf_counter()-start, 3),
                                   digest=run.digest(trace), stats=stats))
        print(stats, flush=True)
        return
    declared = json.loads(report.read_text())
    if declared['digest'] != run.digest(trace):
        raise ValueError('trace changed')
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for case, row in zip(schedule(pair), rows, strict=True):
        if command == 'rerun':
            events.clear()
        audit(case, row, command == 'rerun')
        if command == 'rerun' and events != row['events']:
            raise ValueError('uncached decisions differ')
    if declared['stats'] != summary(rows, pair):
        raise ValueError('summary changed')
    print(command, pair, len(rows), 'games verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'check', 'rerun'))
    parser.add_argument('--pair', choices=PLAN['pairs'])
    args = parser.parse_args()
    frozen = HERE/'protocol.json'
    if args.command == 'freeze':
        if any(HERE.glob('V6-*.jsonl')):
            raise ValueError('already evaluated')
        run.write_json(frozen, dict(utc=datetime.now(timezone.utc).isoformat(), definition=protocol()))
    else:
        if protocol() != json.loads(frozen.read_text())['definition']:
            raise ValueError('freeze mismatch')
        for pair in [args.pair] if args.pair else PLAN['pairs']:
            play(pair, args.command)
