"""Ex-post attribution, comparing each deviating game with V5 on all seats."""
from collections import defaultdict
import json
from time import perf_counter

from benchmarks.guandan import run
from projects.guandan.game import deal
from engines.guandan import tempo
from .collect import HERE, check
from .match import verify, schedule


def diagnose(split):
    path = HERE/f'{split}.jsonl'
    if run.digest(path) != json.loads((HERE/f'{split}.json').read_text())['digest']:
        raise ValueError('trace changed')
    run.PLAYERS['V5'] = tempo.choose
    outcomes = []
    categories = defaultdict(list)
    for line, (_, seed, level, side) in zip(path.read_text().splitlines(), schedule(split), strict=True):
        check()
        row = json.loads(line)
        changed = [e for e in row['events'] if e['base'] != e['choice']]
        if not changed:
            continue
        first = changed[0]
        step = first['step']
        old = run.game('V5-V5', seed, level, side)
        if old['moves'][:step] != row['moves'][:step] or old['moves'][step] != first['base']:
            raise ValueError('first deviation mismatch')
        state = deal(seed, level)
        for a in row['moves'][:step]:
            state = state.play(a)
        obs = state.observe()
        if obs.order or obs.seat != first['seat'] or tempo.choose(obs) != first['base']:
            raise ValueError('invalid attribution')
        group = ('partner' if first['friend'] else 'opponent') + ('_pass' if first['choice']==0 else '_take')
        record = dict(seed=seed, side=side, step=step, changes=len(changed), group=group,
                      old=old['net'], new=row['net'], target=obs.target.label(), counts=list(obs.counts),
                      before=obs.moves[first['base']].label(), after=obs.moves[first['choice']].label())
        outcomes.append(record)
        categories[group].append(record)

    def describe(records):
        return dict(games=len(records), gain=sum(r['new']-r['old'] for r in records),
                    won_back=sum(r['new']>0>r['old'] for r in records),
                    lost=sum(r['new']<0<r['old'] for r in records),
                    more_than_one=sum(r['changes']>1 for r in records))
    stats = json.loads((HERE/f'{split}.json').read_text())['stats']
    overall = describe(outcomes)
    if (overall['gain'] != round(stats['net']['mean']*stats['games'])
            or overall['won_back']-overall['lost'] != stats['games_won']-stats['deals']):
        raise ValueError('counterfactual sum mismatch')
    return dict(total=overall, categories={k:describe(v) for k,v in categories.items()}, games=outcomes)


if __name__ == '__main__':
    verify()
    target = HERE/'diagnostics.json'
    begin = perf_counter()
    results = {s:diagnose(s) for s in ('pilot','development')}
    if target.exists():
        if json.loads(target.read_text())['results'] != results:
            raise ValueError('diagnostics changed')
    else:
        run.write_json(target, dict(wall_s=round(perf_counter()-begin,3), results=results))
    print(json.dumps({s:{k:v for k,v in data.items() if k!='games'} for s,data in results.items()}, indent=2))
