"""Whole-deal bootstrap for league challengers against two frozen opponents."""
import argparse
import json
from pathlib import Path
import numpy as np
from challenge.stats import verify, sign_test
from .arena import MODES, load


def metric(values, draws=100000, seed=751137, endpoints=8):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Finite, nonempty deal outcomes required')
    if type(draws) is not int or draws < 1000 or type(endpoints) is not int or endpoints < 1:
        raise ValueError('Invalid bootstrap settings')
    values, counts = np.unique(a, return_counts=True)
    boot = np.random.default_rng(seed).multinomial(len(a), counts / len(a), size=draws) @ values / len(a)
    return dict(mean=float(a.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                ci_adjusted=np.quantile(boot, [.025/endpoints, 1-.025/endpoints]).tolist())


def summary(pairs, draws=100000, seed=751137, endpoints=8):
    replay = verify(pairs)
    wins = [sum(g['winner'] == g['seat'] for g in pair)/2 for pair in pairs]
    net = [sum(g['score'] for g in pair)/2 for pair in pairs]
    win = metric(wins, draws, seed, endpoints)
    score = metric(net, draws, seed, endpoints)
    return dict(deals=len(pairs), games=2*len(pairs), win=win, net=score,
                sweeps=[wins.count(1.), wins.count(.5), wins.count(0.)],
                sign=dict(win=sign_test(wins.count(1.), wins.count(0.)),
                          net=sign_test(sum(x > 0 for x in net), sum(x < 0 for x in net))),
                passed=win['ci95'][0] > .5 and score['ci95'][0] > 0,
                passed_adjusted=win['ci_adjusted'][0] > .5 and score['ci_adjusted'][0] > 0,
                replay=replay)


def evaluate(paths, draws=100000, seed=751137, endpoints=8):
    paths = [Path(p) for p in paths]
    rows = [row for path in paths for row in load(path)]
    if not rows or len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('Empty input or repeated deals')
    return dict(bootstrap=dict(unit='whole deal, both swapped seats', draws=draws,
                               seed=seed, adjusted_endpoints=endpoints),
                opponents={mode: summary([r['games'][mode] for r in rows], draws, seed, endpoints)
                           for mode in MODES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--draws', type=int, default=100000)
    args = parser.parse_args()
    result = evaluate(args.paths, draws=args.draws)
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)
