"""Time single-policy decisions on disjoint public views. No strength selection."""
import argparse
from hashlib import sha256
import json
from platform import machine, python_version
from time import perf_counter_ns

import numpy as np

from research.pp45.adapt import choose, one_lead, two_leads
from research.pp45.anchored import Policy
from research.pp45.rule_player import _routes
from research.pp45.transfer import priors
from research.pp45.unseen import offset
from pp45.engine import deal
from pp45.player import View
from . import train, trial
from .design import HERE, PROFILE, RULES, SEEDS, digest, save, seeds

OUT = HERE / "profile.json"
ARMS = ("old", "direct", "hyper", "zero", "kl256", "kl1024", "free1024",
        "scratch256", "scratch1024", "scratch4096", "scratch8192", "kl4096")


def distribution(samples):
    values = np.asarray(samples)
    return dict(n=len(values), median=float(np.median(values)), mean=float(values.mean()),
                p95=float(np.quantile(values, .95)))


def public_games(keys, old):
    for key in keys:
        state = deal(key)
        game = []
        while state.winner is None:
            v = View.from_state(state)
            game.append(v)
            state = state.play(v.actions[choose(v, 10, old)])
        yield game


def run():
    trial.verify()
    models, event, weights = train.load(), train.event(), train.heads()
    keys = list(seeds(PROFILE[0]))
    # Hold base weights in memory. No test inputs enter these timings.
    games = list(public_games(keys, models["hyper"].bind(10)))
    records = {}
    trace = sha256()
    for name in ARMS:
        records[name] = {}
        for r in RULES:
            b = 10 if name == "old" else r.bomb
            for fn in (priors, _routes, one_lead, two_leads):
                fn.cache_clear()
            bind, actions = [], []
            for i, game in enumerate(games):
                key = (r.key, SEEDS[i % len(SEEDS)], name)
                t = perf_counter_ns()
                actor = None
                if name.startswith("scratch"):
                    head = weights[key]
                else:
                    head = models["direct" if name == "direct" else "hyper"].bind(b)
                    if name not in ("old", "direct", "hyper"):
                        w = offset(r, event) if name == "zero" else weights[key]
                        actor = Policy(b, head, w)
                bind.append((perf_counter_ns()-t)/1000)
                for v in game:
                    t = perf_counter_ns()
                    idx = actor(v) if actor else choose(v, b, head)
                    actions.append((perf_counter_ns()-t)/1000)
                    if not 0 <= idx < len(v.actions):
                        raise ValueError("Illegal action")
                    trace.update(int(idx).to_bytes(4, "little"))
            records[name][r.key] = dict(bind_us=distribution(bind), decision_us=distribution(actions))
    # Measure a first full legal game on each rule from a warm, loaded source model.
    first = {}
    for r in RULES:
        elapsed = []
        for k in keys:
            priors.cache_clear()
            _routes.cache_clear()
            t = perf_counter_ns()
            p = Policy(r.bomb, models["hyper"].bind(r.bomb), offset(r, event))
            state = deal(k)
            while state.winner is None:
                v = View.from_state(state)
                state = state.play(v.actions[p(v)])
            r.scores(state, r.bomb)
            elapsed.append((perf_counter_ns()-t)/1e6)
        first[r.key] = distribution(elapsed)
    return dict(lock=digest(trial.LOCK), code=digest(HERE / "profile.py"), platform=machine(),
                python=python_version(), numpy=np.__version__, trace=trace.hexdigest(),
                games=len(keys), timed=records, zero_game_ms=first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("time", "check"))
    args = parser.parse_args()
    report = run()
    if args.mode == "time":
        save(OUT, report)
    else:
        old = json.loads(OUT.read_bytes())
        if any(old[k] != report[k] for k in ("lock", "code", "trace", "games")):
            raise ValueError("Timed decisions changed")
    print(args.mode, report["trace"])
