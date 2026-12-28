"""Measure scalar selection on common public views, without test or training hands."""
import argparse
from hashlib import sha256
import json
from time import perf_counter_ns

from benchmarks.pp45_unseen.profile import distribution, public_games
from research.pp45.adapt import one_lead, two_leads
from research.pp45.rule_player import _routes
from research.pp45.transfer import priors
from . import arena, train, trial
from .design import HERE, RULES, SEEDS, TIME, digest, keys, save

OUT = HERE/"profile.json"


def measure():
    trial.verify()
    bank = train.heads()
    games = list(public_games(keys(TIME[0]), train.source()[0].bind(10)))
    records = {}
    h = sha256()
    for name in ("oldzero", "mix", "sf", "old1024", "focus1024", "all1024", "scratch8192"):
        records[name] = {}
        for rule in RULES:
            players = [arena.scalar(bank, rule, name, s) for s in SEEDS]
            for fn in (priors, _routes, one_lead, two_leads):
                fn.cache_clear()
            costs = []
            for i, game in enumerate(games):
                actor = players[i % len(players)]
                for v in game:
                    start = perf_counter_ns()
                    idx = actor(v)
                    costs.append((perf_counter_ns()-start)/1000)
                    if not 0 <= idx < len(v.actions):
                        raise ValueError("Illegal move")
                    h.update(int(idx).to_bytes(4, "little"))
            records[name][rule.key] = distribution(costs)
    return dict(lock=digest(trial.LOCK), games=len(games), decisions=h.hexdigest(), us=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("time", "check"))
    args = parser.parse_args()
    record = measure()
    if args.mode == "time":
        save(OUT, record)
    elif any(record[k] != json.loads(OUT.read_bytes())[k] for k in ("lock", "games", "decisions")):
        raise ValueError("Changed actions in profile")
    print(record["decisions"])
