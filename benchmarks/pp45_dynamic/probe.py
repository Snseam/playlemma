"""Compare frozen policies on the same public choices, separate from match testing."""
import argparse
import json

import numpy as np

from benchmarks.pp45_adapt.train import quad
from research.pp45.adapt import situation
from research.pp45.anchored import encoding, log_policy
from research.pp45.dynamic import protection
from research.pp45.rule_player import RulePlayer
from research.pp45.transfer import candidates
from pp45.engine import deal
from pp45.player import View
from .train import BONUSES, HERE, MODES, SEEDS, digest, load, read, save
from .trial import PROBE, SPEC, plan, rounded

RESULT = HERE / "probe.json"


def positions(b, model, weights):
    frozen = RulePlayer(b, model)
    old_output = model.bind(10).output
    first, count = PROBE
    for seed in range(first, first + count):
        state = deal(seed)
        if not any(map(quad, state.hands)):
            continue
        while state.winner is None:
            v = View.from_state(state)
            ids = candidates(v)
            if len(ids) > 1 and not situation(v):
                base, phi = encoding(v, frozen.adapter, ids)
                ref = log_policy(base)
                score, tv, gap = protection(ref[None, :], phi[None, :, :], old_output)
                values = base + weights @ phi.T
                logs = log_policy(values)
                kl = (np.exp(logs) * (logs - ref)).sum(axis=-1)
                changed = values.argmax(axis=-1) != base.argmax()
                yield score[0], tv[0], gap[0], kl.mean(axis=1), changed.mean(axis=1)
            state = state.play(v.actions[frozen(v)])


def summarize(records):
    n = len(records)
    score, tv, gap, kl, changed = (np.asarray(v) for v in zip(*records, strict=True))
    order = score.argsort()
    q = n // 4

    def group(ids):
        return dict(states=len(ids), mean_tv=rounded(tv[ids].mean()), mean_gap=rounded(gap[ids].mean()),
                    measures={k: dict(kl=rounded(kl[ids, i].mean()),
                                      changed=rounded(changed[ids, i].mean())) for i, k in enumerate(MODES)})
    return dict(all=group(order), low=group(order[:q]), high=group(order[-q:]))


def run(check):
    if plan() != json.loads(SPEC.read_bytes()):
        raise ValueError("Frozen inputs changed")
    if not check and RESULT.exists():
        raise FileExistsError(RESULT)
    weights = {(r["bonus"], r["mode"], r["seed"]): r["weights"] for r in read()}
    pools = {}
    model = load()["hyper"]
    for b in BONUSES:
        w = np.asarray([[weights[b, m, s] for s in SEEDS] for m in MODES])
        pools[str(b)] = list(positions(b, model, w))
    report = dict(protocol=digest(SPEC), by_bonus={b: summarize(rows) for b, rows in pools.items()},
                  pooled=summarize([row for rows in pools.values() for row in rows]))
    if check:
        if json.loads(RESULT.read_bytes()) != report:
            raise ValueError("Probe changed")
    else:
        save(RESULT, report)
    print(report["pooled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "check"))
    run(parser.parse_args().mode == "check")
