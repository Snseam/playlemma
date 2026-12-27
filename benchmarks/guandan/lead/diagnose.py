"""Descriptive first-divergence counts on the already scored development trace."""
from collections import Counter, defaultdict
import json

from benchmarks.guandan import run
from . import match


def diagnose():
    trace, path = match.paths('dev')
    report = json.loads(path.read_text())
    if run.digest(trace) != report['sha256'] or run.digest(match.LOCK) != report['protocol']:
        raise ValueError('holdout inputs changed')
    result = report['result']
    kinds = defaultdict(Counter)
    totals = Counter()
    assignments = defaultdict(list)
    for line, cases in zip(trace.read_text().splitlines(), match.plan('dev'), strict=True):
        match.dmc.guard()
        rows = json.loads(line)
        for row, case in zip(rows, cases, strict=True):
            if tuple(row[k] for k in ('pair','seed','level','side')) != case:
                raise ValueError('wrong deal')
            assignments[row['pair']].append(row)
        for base, new in zip(rows[:2], rows[2:], strict=True):
            diff = next((e for e in new['leads'] if e['base'] != e['choice']), None)
            if not diff:
                if base['moves'] != new['moves']:
                    raise ValueError('unexplained difference')
                continue
            before = diff['base_after']
            if before is None:
                kind = 'unmatched_pattern'
            elif before == diff['after']:
                kind = 'same'
            else:
                kind = 'shorter' if before > diff['after'] else 'longer'
            net = new['net'] - base['net']
            change = int(new['net'] > 0) - int(base['net'] > 0)
            kinds[kind].update(games=1, net=net, heads=change, positive=int(net > 0),
                               negative=int(net < 0), loss_to_win=int(change == 1),
                               win_to_loss=int(change == -1))
            totals.update(games=1, net=net, heads=change)
    for pair, rows in assignments.items():
        match.dmc.guard()
        checked = run.interval(rows)
        if any(checked[k] != result['stats'][pair][k] for k in checked):
            raise ValueError('reference paired statistics disagree')
    delta = result['stats']['Lead_minus_V7']
    if (totals['games'] != result['coverage']['changed_games']
            or totals['net'] != delta['total_net'] or totals['heads'] != delta['wins']):
        raise ValueError('first-change totals disagree')
    return dict(trace=report['sha256'], role='post-hoc, no new matches, not causal',
                first_change=kinds, totals=totals)


if __name__ == '__main__':
    result = diagnose()
    out = match.HERE/'diagnostics.json'
    if out.exists():
        if result != json.loads(out.read_text()):
            raise ValueError('diagnostics changed')
    else:
        run.write_json(out, result)
    print(json.dumps(result, indent=2))
