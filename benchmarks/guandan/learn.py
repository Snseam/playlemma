"""Offline V3 training and single-use frozen comparison with the V2 default."""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from random import Random
from statistics import mean
from time import perf_counter

from engines.guandan.policy import choose
from engines.guandan.rerank import FEATURES, Reranker, candidates, contrasts, fit
from projects.guandan.game import deal
from . import run

HERE = run.HERE / "v3"
TRAINING = HERE / "training.json"
MODEL = HERE / "model.json"
FREEZE = HERE / "protocol.json"
TRACE = HERE / "holdout.jsonl"
REPORT = HERE / "holdout.json"
PLAN = {
    "train": [84310001, 390], "validation": [84320001, 78], "holdout": [84330001, 260],
    "level": "2 + offset % 13", "sampling": "at most one eligible decision per seat per deal",
    "ridge": 10.0, "margin": 0.15, "opponent": "V2",
    "primary": "V3-V2 net upgrade points, lower end of paired 95% interval > 0",
    "bootstrap": run.PLAN["bootstrap"],
}


def deals(split):
    first, count = PLAN[split]
    for i in range(count):
        yield first + i, 2 + i % 13


def finish(state):
    while state.turn is not None:
        state = state.play(choose(state.observe()))
    return state


def samples(seed, level):
    """Only the referee executes the other hidden hands in a labelled rollout."""
    state = deal(seed, level)
    windows = [[] for _ in range(4)]
    while state.turn is not None:
        obs = state.observe()
        choice = choose(obs)
        options = candidates(obs)
        if options:
            if choice != options[0]:
                raise ValueError("counterfactual baseline disagrees with V2")
            windows[obs.seat].append((state, options))
        state = state.play(choice)
    scores = state.scores
    # Sampling uses a separate local stream; neither policy receives the seed.
    rng = Random(seed + 17000000)
    for seat, pool in enumerate(windows):
        if pool:
            start, options = rng.choice(pool)
            vectors = contrasts(start.observe(), options)
            gains = [finish(start.play(a)).scores[seat] - scores[seat] for a in options[1:]]
            yield vectors, gains


def collect(split):
    return [row for seed, level in deals(split) for row in samples(seed, level)]


def summarize(data, model):
    residuals = []
    gains = []
    decisions = []
    for xs, ys in data:
        residuals.extend((model.predict(x) - y) ** 2 for x, y in zip(xs, ys, strict=True))
        gains.extend(ys)
        index = model.select(xs)
        if index:
            decisions.append(ys[index-1])
    return {
        "states": len(data), "alternatives": len(gains), "changes": len(decisions),
        "zero_mse": mean(y*y for y in gains), "fit_mse": mean(residuals),
        "mean_change_per_state": sum(decisions) / len(data),
        "beneficial": sum(y > 0 for y in decisions), "harmful": sum(y < 0 for y in decisions),
        "rows_sha256": hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest(),
    }


def training():
    data = collect("train")
    rows = (pair for xs, ys in data for pair in zip(xs, ys, strict=True))
    model = Reranker(fit(rows, PLAN["ridge"]), PLAN["margin"])
    weights = dict(features=list(FEATURES), coefficients=list(model.weights), margin=model.margin)
    evidence = dict(train=summarize(data, model), validation=summarize(collect("validation"), model))
    return weights, evidence


def manifest():
    run.verify_freeze()
    files = [run.PROTOCOL, run.ROOT / "engines/guandan/rerank.py",
             run.ROOT / "benchmarks/guandan/learn.py", TRAINING, MODEL]
    return dict(plan=PLAN, sha256={str(f.relative_to(run.ROOT)): run.digest(f) for f in files})


def train():
    if any(p.exists() for p in (MODEL, TRAINING, FREEZE, TRACE, REPORT)):
        raise FileExistsError("V3 records already exist. Use rerun for in-memory verification.")
    HERE.mkdir(exist_ok=True)
    start = perf_counter()
    weights, evidence = training()
    run.write_json(MODEL, weights)
    run.write_json(TRAINING, dict(evidence=evidence, wall_s=round(perf_counter()-start, 3),
                                 python=platform.python_version(), machine=platform.machine()))
    run.write_json(FREEZE, dict(frozen_utc=datetime.now(timezone.utc).isoformat(), manifest=manifest()))
    print(TRAINING.read_text())


def load():
    if json.loads(FREEZE.read_text())["manifest"] != manifest():
        raise ValueError("V3 protocol mismatch")
    params = json.loads(MODEL.read_text())
    if params["features"] != list(FEATURES):
        raise ValueError("feature mismatch")
    return Reranker(tuple(params["coefficients"]), params["margin"])


def schedule():
    for seed, level in deals("holdout"):
        for side in (0, 1):
            yield "V3-V2", seed, level, side


def holdout():
    if TRACE.exists() or REPORT.exists():
        raise FileExistsError("holdout results are immutable")
    run.PLAYERS["V3"] = load()
    started = datetime.now(timezone.utc)
    t = perf_counter()
    rows = [run.game(*case) for case in schedule()]
    elapsed = perf_counter() - t
    with TRACE.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
    stats = run.summarize(rows)
    run.write_json(REPORT, dict(started_utc=started.isoformat(), python=platform.python_version(),
                                machine=platform.machine(), wall_s=round(elapsed, 3),
                                sha256=run.digest(TRACE), summary=stats,
                                primary_passed=stats["V3-V2"]["net"]["ci95"][0] > 0))
    print(REPORT.read_text())


def verify(rerun):
    model = load()
    run.PLAYERS["V3"] = model
    if rerun:
        weights, evidence = training()
        if weights != json.loads(MODEL.read_text()) or evidence != json.loads(TRAINING.read_text())["evidence"]:
            raise ValueError("training mismatch")
    report = json.loads(REPORT.read_text())
    if report["sha256"] != run.digest(TRACE):
        raise ValueError("trace mismatch")
    rows = [json.loads(line) for line in TRACE.read_text().splitlines()]
    for recorded, case in zip(rows, schedule(), strict=True):
        current = run.game(*case, replay=None if rerun else recorded["moves"])
        if any(recorded[key] != current[key] for key in current.keys() - {"policy_ns"}):
            raise ValueError(f"decision mismatch: {case}")
    stats = run.summarize(rows)
    if stats != report["summary"] or report["primary_passed"] != (stats["V3-V2"]["net"]["ci95"][0] > 0):
        raise ValueError("V3 summary mismatch")
    print(f"V3 verified · {len(rows)} games · retrained={rerun}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "holdout", "check", "rerun"))
    command = parser.parse_args().command
    if command == "train":
        train()
    elif command == "holdout":
        holdout()
    else:
        verify(command == "rerun")
