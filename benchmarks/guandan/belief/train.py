"""Fit a residual-hand likelihood ratio by ranking 1 real vs 15 sampled hands."""
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

from benchmarks.guandan import run
from . import examples

HERE = Path(__file__).resolve().parent
PARAM = dict(seed=851223, width=32, epochs=12, batch=128, lr=.003, decay=.0005)


def load(path):
    import numpy as np
    data = examples.data()
    splits = [[], []]
    with gzip.open(path, 'rt') as src:
        for row, line in zip(data, src, strict=True):
            seed, frames = json.loads(line)
            if row['seed'] != seed:
                raise ValueError('seed mismatch')
            for _, _, group in frames:
                splits[int(seed >= 85210001)].append(group)
    return [np.asarray(array, 'float32') for array in splits]


def fit(path):
    import numpy as np
    import torch as t
    start = perf_counter()
    t.set_num_threads(1)
    t.manual_seed(PARAM['seed'])
    train, dev = load(path)
    mean = train.mean(axis=(0, 1), dtype='float64')
    scale = train.std(axis=(0, 1), dtype='float64').clip(min=.3)

    def tensor(x):
        return t.tensor((x-mean)/scale, dtype=t.float32)

    x, y = map(tensor, (train, dev))
    model = t.nn.Sequential(t.nn.Linear(x.shape[2], PARAM['width']), t.nn.Tanh(),
                            t.nn.Linear(PARAM['width'], 1, bias=False))
    optimizer = t.optim.AdamW(model.parameters(), lr=PARAM['lr'], weight_decay=PARAM['decay'])

    def metrics(inp):
        with t.no_grad():
            q = model(inp).squeeze(-1)
            wins = (q[:, :1] > q[:, 1:]).float() + .5 * (q[:, :1] == q[:, 1:]).float()
            tops = (q >= q[:, :1]).sum(1)
            first = ((q.max(1).values == q[:, 0])/tops).mean()
            return dict(groups=len(q), nll=float(-q.log_softmax(1)[:, 0].mean()),
                        pairwise=float(wins.mean()), top1_split_ties=float(first))

    for epoch in range(PARAM['epochs']):
        for indices in t.randperm(len(x)).split(PARAM['batch']):
            q = model(x[indices]).squeeze(-1)
            loss = -q.log_softmax(1)[:, 0].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    params = dict(mean=mean.tolist(), scale=scale.tolist(), w1=model[0].weight.detach().T.tolist(),
                  bias=model[0].bias.detach().tolist(), w2=model[2].weight.detach()[0].tolist())
    report = dict(params=PARAM, torch=t.__version__, numpy=np.__version__,
                  negatives=examples.NEGATIVES, uniform_nll=float(np.log(x.shape[1])),
                  train=metrics(x), validation=metrics(y), elapsed_s=round(perf_counter()-start, 3),
                  sha256={p: run.digest(HERE/p) for p in ('train.jsonl', 'validation.jsonl')})
    return params, report


if __name__ == '__main__':
    weights, report = fit(Path(sys.argv[1]))
    if '--check' in sys.argv:
        if weights != json.loads((HERE / 'ranker.json').read_text()):
            raise ValueError('retraining changed weights')
    else:
        run.write_json(HERE/'ranker.json', weights)
        run.write_json(HERE/'training.json', report)
    print(json.dumps(report, indent=2))
