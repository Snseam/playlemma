"""Fresh paired head-to-head. Both adapters observe the rule and use the same solver."""
import argparse
from hashlib import sha256
import json

import numpy as np

from research.pp45.rule_player import RulePlayer
from pp45.engine import deal
from pp45.player import View
from .data import PLAN, scores
from .train import HERE, digest, load, save
from .trial import FREEZE, ROOT, interval, protocol

FIRST = 928400001
COUNT = 32768
LOCK = HERE / "duel_protocol.json"
REPORT = HERE / "duel_results.json"


def plan():
    if json.loads(FREEZE.read_bytes()) != protocol():
        raise ValueError("Primary experiment changed")
    for spec in PLAN.values():
        if not (FIRST >= spec["first"] + spec["deals"] or FIRST + COUNT <= spec["first"]):
            raise ValueError("Overlapping deals")
    return dict(primary_sha256=digest(FREEZE), duel_sha256=digest(HERE / "duel.py"),
                player_sha256=digest(ROOT / "research/pp45/rule_player.py"),
                first=FIRST, deals=COUNT, bonuses=PLAN["test"]["bonuses"],
                comparison="hyper vs direct, same exact ending solver on both sides",
                primary="Hyper net per game, averaged over seats and bonuses per deal. "
                        "Paired 95% normal interval, lower bound > 0. Win rate descriptive.")


def play(initial, players):
    if players[0].bonus != players[1].bonus:
        raise ValueError("Rule mismatch")
    state = initial
    while state.winner is None:
        v = View.from_state(state)
        i = players[v.seat](v)
        if type(i) is not int or not 0 <= i < len(v.actions):
            raise ValueError("Illegal move")
        state = state.play(v.actions[i])
    return state


def stats(rows):
    return dict(net=interval(rows[:, 0]), win=interval(rows[:, 1]))


def evaluate(spec):
    models = load()
    pairs = {b: (RulePlayer(b, models["hyper"]), RulePlayer(b, models["direct"]))
             for b in spec["bonuses"]}
    rows = np.empty((spec["deals"], len(pairs), 2, 2), dtype=np.int16)
    trace = sha256()
    for n in range(spec["deals"]):
        initial = deal(spec["first"] + n)
        # Both players are identical unless a hand contains a quad. Cards only leave hands.
        shared = not any(h.count(r) == 4 for h in initial.hands for r in h)
        common = play(initial, next(iter(pairs.values()))) if shared else None
        for j, (bonus, pair) in enumerate(pairs.items()):
            for seat in (0, 1):
                end = common or play(initial, pair if seat == 0 else pair[::-1])
                rows[n, j, seat] = (scores(end, bonus)[seat], end.winner == seat)
        trace.update(rows[n].astype("<i2").tobytes())
    by_deal = rows.mean(axis=2)
    overall = stats(by_deal.mean(axis=1))
    return dict(protocol=digest(LOCK), outcomes_sha256=trace.hexdigest(),
                games_per_rule=2 * len(rows), overall=overall, passed=overall["net"]["low"] > 0,
                by_bonus={str(b): stats(by_deal[:, j]) for j, b in enumerate(pairs)})


def run(command):
    spec = plan()
    if command == "freeze":
        save(LOCK, spec)
        return
    if json.loads(LOCK.read_bytes()) != spec:
        raise ValueError("Duel protocol changed")
    if command == "test" and REPORT.exists():
        raise FileExistsError("Use check to reproduce the duel")
    result = evaluate(spec)
    if command == "test":
        save(REPORT, result)
    elif result != json.loads(REPORT.read_bytes()):
        raise ValueError("Duel outcomes have changed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("freeze", "test", "check"))
    run(cli.parse_args().command)
