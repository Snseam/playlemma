"""Audit trajectories, compute paired intervals and optionally refit on new V5 labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.initiative import collect, train
from engines.guandan import tempo
from projects.guandan.game import deal
from .arena import HERE, JOBS, PAIRS, PLAN, model, read, throttle
from .policy import Take


def retrain(folder):
    # This is a NEW fitted candidate. Never use its weights in comparisons
    # against the original V7 without a new, independent protocol.
    groups = [r['frames'] for r in read('train', folder)]
    if len(groups) != 5850:
        raise ValueError('training partition mismatch')
    begin = perf_counter()
    params = train.fit(groups[:5200])
    result = train.summarize(groups[5200:], params)
    best = max(result['margins'], key=lambda r:(r['selection_score'],r['margin']))
    params['margin'] = best['margin']
    run.write_json(folder/'candidate.json', params)
    run.write_json(folder/'fit.json', dict(train_deals=5200, validation_deals=650, evidence=result,
                   digest=run.digest(folder/'candidate.json'), seconds=round(perf_counter()-begin, 3)))


def variants(obs):
    base = tempo.choose(obs)
    full = model()(obs)
    take = Take(model())(obs)
    allowed = not obs.order and obs.target is not None and obs.leader % 2 != obs.seat % 2 and base == 0
    if take != (full if allowed else base):
        raise ValueError('ablation mask failure')
    return {'V5':base, 'V7':full, 'Take':take}


def standalone(item):
    run.PLAYERS.update(V5=tempo.choose, V7=model(), Take=Take(model()))
    timings = Counter()
    for row in item['rows']:
        case = row['pair'], item['seed'], item['level'], row['side']
        start = perf_counter()
        ref = run.game(*case)
        timings[row['pair']] += perf_counter()-start
        if any(row[k] != ref[k] for k in ('order','moves','net')):
            raise ValueError(f'uncoupled policy mismatch {case}')
    return timings


def verify_rows(item):
    # Audit every unique move list with the original referee. Two identical
    # move lists always induce the same state for a single deal and level.
    paths = {}
    expected = [(pair,s) for pair in PAIRS for s in (0,1)]
    for row, (pair,side) in zip(item['rows'], expected, strict=True):
        if row['pair'] != pair or row['side'] != side:
            raise ValueError('wrong comparison order')
        key = tuple(row['moves'])
        if key not in paths:
            s = deal(item['seed'], item['level'])
            frames = []
            for a in key:
                frames.append(s)
                s = s.play(a)
            if s.turn is not None:
                raise ValueError('incomplete game')
            paths[key] = (s,frames)
        final, frames = paths[key]
        if list(final.order) != row['order'] or final.scores[side] != row['net']:
            raise ValueError('result mismatch')
        names = pair.split('-')
        seen = set()
        for step, team, seat, leader, base, chosen in row['changes']:
            obs = frames[step].observe()
            if (step in seen or team != (seat%2 ^ side) or seat != obs.seat or obs.leader != leader
                    or chosen != key[step] or chosen == base or obs.order):
                raise ValueError('intervention record mismatch')
            seen.add(step)
            actions = variants(obs)
            if base != actions['V5'] or chosen != actions[names[team]]:
                raise ValueError('illegal intervention')
    return len(paths)


def intervals(groups):
    """Columns are net and wins, summed over both assignments; divide by 2n."""
    n = len(groups)
    cfg = PLAN['resample']
    rng = Random(cfg['seed'])
    outputs = [[] for _ in groups[0]]
    for i in range(cfg['replicates']):
        if i%100 == 0:
            throttle()
        sample = rng.choices(groups, k=n)
        for col, out in zip(zip(*sample), outputs, strict=True):
            out.append(sum(col)/(2*n))
    results = []
    for col, samples in zip(zip(*groups), outputs, strict=True):
        samples.sort()
        k = len(samples)//40
        results.append(dict(mean=sum(col)/(2*n), ci95=[samples[k],samples[-1-k]]))
    return results


def report(job, folder, every):
    totals = {p:Counter() for p in PAIRS}
    groups, checks, timings = [], 0, Counter()
    shared, unique = 0, 0
    start = perf_counter()
    for i, item in enumerate(read(job,folder)):
        if i%32 == 0:
            throttle()
        unique += verify_rows(item)
        shared += item['nodes']
        if i%every == 0 or i == JOBS[job][1]-1:
            timings.update(standalone(item))
            checks += 1
        group = []
        for j,p in enumerate(PAIRS):
            pair = item['rows'][2*j:2*j+2]
            score = sum(r['net'] for r in pair)
            wins = sum(r['net']>0 for r in pair)
            group.extend((score,wins))
            totals[p]['both_loss_split_both_win_'+str(wins)] += 1
            totals[p]['wins'] += wins
            totals[p]['net'] += score
            for row in pair:
                totals[p]['moves'] += len(row['moves'])
                for team, name in enumerate(p.split('-')):
                    totals[p][name+'_eligible'] += row['options'][team]
                    events = [e for e in row['changes'] if e[1]==team]
                    totals[p][name+'_changes'] += len(events)
                    totals[p][name+'_changed_games'] += bool(events)
                    for _,_,seat,leader,base,_ in events:
                        kind = 'mate' if seat%2 == leader%2 else 'opponent'
                        totals[p][name+'_'+kind+('_take' if base==0 else '_pass')] += 1
        group.extend([group[0]-group[2],group[1]-group[3]])
        groups.append(tuple(group))
    metrics = intervals(groups)
    tables = {}
    for j,p in enumerate((*PAIRS, 'Take_minus_V7_vs_V5')):
        net, win = metrics[2*j:2*j+2]
        tables[p] = dict(net=net, win=win, counts=dict(totals.get(p,{})))
        if p in PAIRS:
            tables[p]['both_positive'] = net['ci95'][0] > 0 and win['ci95'][0] > .5
    result = dict(deals=len(groups), games=len(groups)*6, distinct_paths=unique, shared_nodes=shared,
                  schedule=job, standalone_deals=checks, every=every, stats=tables)
    target = folder/'report.json'
    if target.exists():
        if json.loads(target.read_text())['result'] != result:
            raise ValueError('summary changed')
    else:
        run.write_json(target,dict(result=result, standalone_wall_s=dict(timings),
                                  verification_s=round(perf_counter()-start,3)))
    print(json.dumps(tables, indent=2), flush=True)


def verify_training(job, folder, every):
    tested = 0
    for i, item in enumerate(read(job,folder)):
        throttle()
        if i%every == 0 or i == JOBS[job][1]-1:
            expected = collect.interventions(item['seed'], item['level'])
            if json.loads(json.dumps(expected)) != item:
                raise ValueError('supervision changed')
            tested += 1
    print('verified V5 labels', tested, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', choices=JOBS)
    parser.add_argument('--folder', type=Path)
    args = parser.parse_args()
    destination = args.folder or HERE/args.job
    stride = 1 if 'pilot' in args.job.lower() else 97
    if args.job.startswith('train'):
        verify_training(args.job, destination, stride)
    else:
        report(args.job, destination, stride)
