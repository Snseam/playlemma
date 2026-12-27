"""Read-only arithmetic audit without model runtimes or opponent weights."""
from collections import Counter
from hashlib import sha256
import json
from math import exp, isclose
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text())


def check(value, expected, label):
    if isinstance(expected, float):
        if isclose(value, expected, rel_tol=1e-11, abs_tol=1e-12):
            return
    elif value == expected:
        return
    raise ValueError(f'{label} mismatch: {value} != {expected}')


def estimate(event, params, kinds, extra):
    inputs = [1, *(int(k == event['kind']) for k in kinds)]
    if extra:
        inputs.extend(event['x'])
    cols = zip(inputs, params['weights'], params['mean'], params['scale'], strict=True)
    logit = sum(w * (x-m)/s for x,w,m,s in cols)
    return 1 / (1 + exp(-logit))


def audit():
    plan = read('protocol.json')['definition']
    model = read('model.json')
    check(digest('study.py'), plan['study'], 'runner')
    check(digest('diagnostic.py'), plan['features'], 'predictors')
    check(model['protocol'], digest('protocol.json'), 'model protocol')
    check(model['fit_events'], digest('fit.events.jsonl'), 'training set')
    kinds = plan['plan']['kinds']
    seeds = set()
    for split, (start, size) in plan['jobs'].items():
        report = read(split+'.json')
        result = report['result']
        check(report['protocol'], model['protocol'], 'split protocol')
        if split != 'pilot':
            check(report['model'], digest('model.json'), 'weights')
        sources = []
        for suffix, key in [('.jsonl','trace'), ('.events.jsonl','events')]:
            name = split + suffix
            check(digest(name), report[key], key)
            sources.append((HERE / name).read_text().splitlines())
        games = []
        for i, trace, events in zip(range(size), *sources, strict=True):
            seed = start+i
            check(seed in seeds, False, 'disjoint deals')
            seeds.add(seed)
            rows, block = json.loads(trace), json.loads(events)
            check((len(rows), len(block)), (4,2), 'paired schedule')
            for side, game in enumerate(block):
                case = (seed, 2+i%13, side)
                check((game['seed'],game['level'],game['side']), case, 'event schedule')
                for name, row in zip(('V7','Keep'), rows[side::2], strict=True):
                    check(row['pair'], name+'-DanZero', 'pair')
                    check((row['seed'],row['level'],row['side']), case, 'game schedule')
                    order = row['order']
                    check(sorted(order), list(range(4)), 'finishers')
                    steps = 4 - order.index(order[0] ^ 2)
                    net = steps if order[0] % 2 == side else -steps
                    check(row['net'], net, 'settlement')
                    check(game[name.lower()], net, 'event net')
                changes = [e['step'] for e in rows[side+2]['leads'] if e['choice'] != e['base']]
                check([e['step'] for e in game['events']], changes, 'triggers')
                for j, e in enumerate(game['events']):
                    check(e['first'], j == 0, 'first')
                    success = bool(e['flags'].get('played')) and e['next_seat'] == e['seat']
                    check(e['failed'], int(not success), 'label')
                    if split == 'holdout':
                        a = estimate(e, model['type'], kinds, False)
                        b = estimate(e, model['public'], kinds, True) if e['kind'] in kinds[:3] else a
                        check(e['type_p'], a, 'type prediction')
                        check(e['public_p'], b, 'public prediction')
                games.append(game)
        for player in ('V7','Keep'):
            values = [g[player.lower()] for g in games]
            score = result['scores'][player]
            check(fmean(values), score['net']['mean'], 'mean net')
            check(fmean(v>0 for v in values), score['head']['mean'], 'head rate')
        for group in ('all','first'):
            cases = [(e, g['keep']-g['v7']) for g in games
                     for e in g['events'] if group == 'all' or e['first']]
            outcome = result[group]
            check(len(cases), outcome['events'], 'count')
            check(Counter(e['reason'] for e,_ in cases), outcome['reasons'], 'reasons')
            check(fmean(d for _,d in cases), outcome['net_change']['mean'], 'paired net')
            if split == 'holdout':
                losses = []
                for key in ('type','public'):
                    loss = fmean((e[key+'_p']-e['failed'])**2 for e,_ in cases)
                    check(loss, outcome['brier_'+key]['mean'], 'Brier')
                    losses.append(loss)
                check(losses[1]-losses[0], outcome['brier_difference']['mean'], 'Brier difference')
        print(split, size, 'deals checked')


if __name__ == '__main__':
    audit()
