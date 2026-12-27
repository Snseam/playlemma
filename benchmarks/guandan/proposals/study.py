"""A higher-coverage proposal. Fixed development histories, no holdout input."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.belief import development
from benchmarks.guandan.frontier.external import DanLM
from projects.guandan.game import deal
from research.guandan.belief import eligible, infer, options, play_out
from research.guandan.prefix import Prefix
from .precompute import data, fingerprint, shortlist

HERE = Path(__file__).resolve().parent


def choice(base, obs, q, proposals):
    """Compare the same three candidates, holding the V6 threshold fixed."""
    indices = options(obs, q)
    if len(indices) < 2:
        return int(q.argmax())
    np = base.np
    with base.torch.inference_mode():
        prefix = Prefix(base, obs)
        worlds = [tuple(map(tuple, hands)) for hands, _ in proposals]
        scores = np.array([score for _, score in proposals])
        penalties = np.asarray(infer(obs, prefix, worlds, history_depth=6))
        joint = .44*scores - 2*penalties
        order = (-joint).argsort(kind='stable')[:10]
        weights = np.exp(joint[order] - joint.max())
        weights /= weights.sum()
        forecast = weights @ play_out(obs, prefix, [worlds[k] for k in order], indices, depth=5)
        advantage = forecast - forecast[0] - 1.5 * (q[indices[0]] - q[indices])
        best = int(advantage.argmax())
        return indices[best] if advantage[best] > .25 else indices[0]


def decisions(base, cache):
    for row in data():
        marker = os.getenv('GD_STOP')
        if marker and Path(marker).exists():
            raise SystemExit('campaign stopped')
        state = deal(row['seed'], row['level'])
        records = []
        for j, a in enumerate(row['moves']):
            obs = state.observe()
            if eligible(obs):
                q = base.forward(*base.inputs(obs))
                if a != int(q.argmax()):
                    raise ValueError('original DanLM proposal differed')
                if abs(q[a]) <= 2.6 and len(options(obs, q)) > 1:
                    proposals = shortlist(obs) if cache is None else cache[fingerprint(obs)]
                    b = choice(base, obs, q, proposals)
                    rec = dict(seed=row['seed'], step=j, seat=obs.seat, original=a, choice=b)
                    if b != a:
                        other = state.play(b)
                        while other.turn is not None:
                            other = other.play(base(other.observe()))
                        rec['new'] = other.scores[obs.seat]
                    records.append(rec)
            state = state.play(a)
        if list(state.order) != row['order']:
            raise ValueError('development trace changed')
        for r in records:
            if 'new' in r:
                r['old'] = state.scores[r['seat']]
            yield r


def once(records):
    """One intervention at most per side. Difference to playing DanLM throughout."""
    seen = set()
    outcomes = {r['seed']: [0, 0] for r in data()}
    for r in records:
        key = (r['seed'], r['seat']%2)
        if 'new' in r and key not in seen:
            seen.add(key)
            delta = outcomes[r['seed']]
            delta[0] += r['new']-r['old']
            delta[1] += int(r['new']>0)-int(r['old']>0)
    return dict(deals=len(outcomes), changes=len(seen),
                net_change=sum(v[0] for v in outcomes.values()),
                heads_change=sum(v[1] for v in outcomes.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=('run', 'report', 'rerun'))
    p.add_argument('--cache', type=Path)
    args = p.parse_args()
    target = HERE/'interventions.jsonl'
    v6 = [json.loads(s) for s in (development.HERE/'development.jsonl').read_text().splitlines()]
    if args.command != 'report':
        cache = None
        if args.cache:
            if run.digest(args.cache) != json.loads((HERE/'preprocessing/trial/receipt.json').read_text())['sha256']:
                raise ValueError('wrong shortlist cache')
            with gzip.open(args.cache, 'rt') as f:
                cache = {h: x for line in f for h,x in json.loads(line)[1]}
        t = perf_counter()
        if args.command == 'run':
            with target.open('x') as f:
                for i, rec in enumerate(decisions(DanLM(), cache)):
                    print(json.dumps(rec, separators=(',', ':')), file=f, flush=True)
                    if i%100 == 99:
                        print(i+1, round(perf_counter()-t, 2), flush=True)
            print('wall_s', round(perf_counter()-t, 3))
        else:
            for actual, line in zip(decisions(DanLM(), cache), target.read_text().splitlines(), strict=True):
                if actual != json.loads(line):
                    raise ValueError('rerun changed')
    other = [json.loads(s) for s in target.read_text().splitlines()]
    for a, b in zip(v6, other, strict=True):
        if any(a[k] != b[k] for k in ('seed', 'step', 'seat', 'original')):
            raise ValueError('incomparable nodes')
    for name, records in [('V6', v6), ('swap640', other)]:
        print(name, development.summarize(records), once(records))
