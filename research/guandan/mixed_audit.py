"""Exact robust and allocation-weighted values for the published audit sample."""
import json
from collections import Counter
from pathlib import Path

from engines.guandan.endgame import security
from engines.guandan.policy import choose
from projects.guandan.game import deal
from .certificates import DEALS, START
from .mixed import solve


def audit():
    stats = Counter()
    positions = []
    for seed in range(START, START + DEALS):
        state = deal(seed, 2 + (seed - START) % 13)
        while state.turn is not None:
            obs = state.observe()
            state = state.play(choose(obs))
            if (len(obs.moves) < 2 or obs.order != (obs.seat ^ 2,)
                    or sum(obs.counts) > 7):
                continue
            pure = security(obs)
            if not pure or not pure.nodes:
                continue
            stats["eligible"] += 1
            row = dict(seed=seed, level=obs.level, step=len(obs.history)+1, pure=max(pure.values))
            robust = solve(obs)
            average = solve(obs, average=True)
            if robust and average:
                if not row["pure"] <= robust.value <= average.value <= 3:
                    raise ValueError("invalid value bounds")
                stats["both_solved"] += 1
                stats["randomization_gain"] += robust.value > row["pure"]
                stats["prior_above_guarantee"] += average.value > robust.value
                stats["root_randomizes"] += max(robust.probabilities) < 1
            for name, answer in (("robust", robust), ("average", average)):
                if answer is None:
                    stats[name + "_skipped"] += 1
                    continue
                stats[name + "_certified"] += 1
                row[name] = dict(value=str(answer.value), mix=list(map(str, answer.probabilities)),
                                 payoffs=list(map(str, answer.payoffs)),
                                 multiplicities=answer.multiplicities, nodes=answer.nodes,
                                 variables=len(answer.proof.primal), rows=len(answer.proof.dual),
                                 pivots=answer.proof.pivots)
            positions.append(row)
    return dict(start=START, deals=DEALS, summary=dict(stats), positions=positions)


if __name__ == "__main__":
    report = audit()
    path = Path(__file__).with_name("mixed_audit.json")
    contents = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        if contents != path.read_text():
            raise ValueError("saved audit does not match")
    else:
        with path.open("x") as output:
            output.write(contents)
    print(report["summary"])
