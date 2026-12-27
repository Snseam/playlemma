"""Small deterministic gradient-boosted regression trees on paired V5 outcomes."""
from datetime import datetime, timezone
import json
from math import sqrt
from statistics import fmean
import sys
from time import perf_counter

from benchmarks.guandan import run
from research.guandan.initiative import FEATURES, predict
from .collect import HERE, check, deals

PARAM = dict(trees=66, depth=4, shrinkage=.08, ridge=50., min_leaf=95,
             bonus_head=2., margins=[.00, .08, .15, .25, .4, .65])
MODEL = HERE/'model.json'
REPORT = HERE/'training.json'


def load(split):
    trace = HERE/f'{split}.jsonl'
    if run.digest(trace) != json.loads((HERE/f'{split}.json').read_text())['sha256']:
        raise ValueError('label digest mismatch')
    data = []
    with trace.open() as src:
        for (seed,level), line in zip(deals(split), src, strict=True):
            obj = json.loads(line)
            if seed != obj['seed'] or level != obj['level']:
                raise ValueError('label schedule mismatch')
            data.append(obj['frames'])
    return data


def outcome(x):
    return x + PARAM['bonus_head'] * (x > 0)


def target(frame):
    return outcome(frame['take']) - outcome(frame['give'])


def fit(frames):
    """Fit least squares to U(take)-U(pass); exact split search over integer bins."""
    rows = [frame for group in frames for frame in group]
    labels = [target(f) for f in rows]
    bias = fmean(labels)
    loss = [y - bias for y in labels]
    cols = []
    for j in range(len(FEATURES)):
        values = [f['x'][j] for f in rows]
        ranks = sorted(set(values))
        order = {v:i for i,v in enumerate(ranks)}
        cols.append((ranks, [order[v] for v in values]))

    def grow(indices, depth):
        n = len(indices)
        total = sum(loss[i] for i in indices)
        ridge, minimum = PARAM['ridge'], PARAM['min_leaf']
        best = total*total/(n+ridge)
        split = None
        if depth and n >= 2*minimum:
            for j, (ranks, col) in enumerate(cols):
                m = len(ranks)
                if m < 2:
                    continue
                counts = [0]*m
                sums = [0.]*m
                for i in indices:
                    k = col[i]
                    counts[k] += 1
                    sums[k] += loss[i]
                left, score = 0, 0.
                for k in range(m-1):
                    left += counts[k]
                    score += sums[k]
                    if left < minimum or n-left < minimum:
                        continue
                    gain = score*score/(left+ridge) + (total-score)**2/(n-left+ridge)
                    if gain > best+1.e-9:
                        best, split = gain, (j,k)
        if split is None:
            value = PARAM['shrinkage'] * total/(n+ridge)
            for i in indices:
                loss[i] -= value
            return value
        j, k = split
        ranks, col = cols[j]
        lo, hi = [], []
        for i in indices:
            (lo if col[i] <= k else hi).append(i)
        return [j, ranks[k], grow(lo, depth-1), grow(hi, depth-1)]

    model = dict(bias=bias, trees=[], features=list(FEATURES))
    for _ in range(PARAM['trees']):
        check()
        model['trees'].append(grow(range(len(rows)), PARAM['depth']))
    return model


def stats(groups, predictions, margin):
    """One-node interventions, clustered by deal for the threshold criterion."""
    changes = take = gain = head = helpful = harmful = 0
    by_deal = []
    for group, preds in zip(groups, predictions, strict=True):
        total = 0.
        for f,v in zip(group, preds, strict=True):
            base = bool(f['original'])
            act = True if v > margin else False if v < -margin else base
            if act == base:
                continue
            changes += 1
            take += act
            before, after = (f['give'],f['take']) if act else (f['take'],f['give'])
            gain += after-before
            head += int(after > 0) - int(before > 0)
            helpful += after > before
            harmful += after < before
            total += outcome(after) - outcome(before)
        by_deal.append(total)
    avg = fmean(by_deal)
    stderr = sqrt(sum((v-avg)**2 for v in by_deal)/(len(groups)*(len(groups)-1)))
    return dict(margin=margin, changes=changes, take=take, pass_count=changes-take,
                net_gain=gain, head_gain=head, helpful=helpful, harmful=harmful,
                utility_per_sampled_deal=avg, selection_score=avg-stderr)


def summarize(groups, model):
    preds = [[predict(model, f['x']) for f in group] for group in groups]
    pairs = [(v, target(f)) for group, pp in zip(groups,preds,strict=True)
             for f,v in zip(group, pp, strict=True)]
    return dict(deals=len(groups), labels=len(pairs), mse=fmean((v-y)**2 for v,y in pairs),
                zero_mse=fmean(y*y for _,y in pairs),
                margins=[stats(groups, preds, m) for m in PARAM['margins']])


def fit_and_select():
    train = load('train')
    model = fit(train)
    result = dict(params=PARAM, train=summarize(train, model),
                  validation=summarize(load('validation'), model))
    # Select once, before pilot. Never inspect pilot or development results here.
    best = max(result['validation']['margins'], key=lambda r: (r['selection_score'],r['margin']))
    model['margin'] = best['margin']
    result['selected'] = best
    return model, result


if __name__ == '__main__':
    check()
    started = datetime.now(timezone.utc).isoformat()
    t = perf_counter()
    model, result = fit_and_select()
    if '--check' in sys.argv:
        if model != json.loads(MODEL.read_text()) or result != json.loads(REPORT.read_text())['data']:
            raise ValueError('training changed')
    else:
        run.write_json(MODEL, model)
        run.write_json(REPORT, dict(started=started, data=result, wall_s=round(perf_counter()-t, 3),
                                    model_sha256=run.digest(MODEL)))
    print('selected', result['selected'], 'seconds', round(perf_counter()-t, 3))
