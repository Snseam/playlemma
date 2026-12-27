"""Train on simulated forced-landlord outcomes, then freeze a single paired evaluation."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

from benchmarks.doudizhu import arena
from engines.doudizhu import bid_model, player
from projects.doudizhu import rules

HERE = Path(__file__).resolve().parent
TRAIN = range(41000001, 41004097)
CALIBRATE = range(42000001, 42000513)
TEST = arena.Block("guard", "v2", ("v3",), 95000001, 512)
LABELS = HERE / "bid_labels.jsonl"
MODEL = HERE / "bid_model.json"
LOCK = HERE / "bid_protocol.json"
MATCHES = HERE / "bid_acceptance.jsonl"
REPORT = HERE / "bid_acceptance.json"


def write_once(path, text):
    with path.open("x") as f:
        f.write(text)


def _label(seed):
    """Force a legal 1-point contract, then use normal V2 policies in all seats."""
    state = rules.deal(seed)
    focus = seed % 3
    while state.landlord is None:
        state = state.step(1 if state.turn == focus else 0)
    if state.landlord != focus:
        raise ValueError("incorrect contract")
    while state.turn is not None:
        state = state.step(player.choose(state.actor(), "v2"))
    return int(state.winner == focus)


def _split(seeds, source=None, rerun=False):
    samples = []
    for seed in seeds:
        label = _label(seed) if source is None or rerun else source[seed]
        if source is not None and source[seed] != label:
            raise ValueError(f"label changed for {seed}")
        x = bid_model.features(rules.deal(seed).hands[seed % 3])
        samples.append((x, label))
    return samples


def training(save=False, rerun=False):
    source = None if save else dict(map(json.loads, LABELS.read_text().splitlines()))
    train = _split(TRAIN, source, rerun)
    calibration = _split(CALIBRATE, source, rerun)
    rows = "".join(json.dumps([seed, pair[1]]) + "\n"
                   for seeds, pairs in ((TRAIN, train), (CALIBRATE, calibration))
                   for seed, pair in zip(seeds, pairs, strict=True))
    model = bid_model.fit(train, calibration)
    output = arena._dump(model)
    if save:
        write_once(LABELS, rows)
        write_once(MODEL, output)
    else:
        archived = json.loads(MODEL.read_text())
        if rows != LABELS.read_text() or model["names"] != archived["names"]:
            raise ValueError("labels or model features do not reproduce")
        for key in ("bias", "offset", "weights", "scale", "mean", "thresholds"):
            a, b = model[key], archived[key]
            if not isinstance(a, list):
                a, b = [a], [b]
            if any(abs(x - y) > 1e-11 for x, y in zip(a, b, strict=True)):
                raise ValueError(f"trained {key} do not reproduce")
    print("training, calibration, mean outcome, intercept adjustment",
          len(TRAIN), len(CALIBRATE), fmean(y for _, y in train), model["offset"])


def protocol():
    inputs = [Path(__file__), Path(arena.__file__), Path(player.__file__), Path(bid_model.__file__),
              Path(rules.__file__), MODEL, LABELS]
    return {
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs},
        "training": [TRAIN.start, TRAIN.stop - 1], "calibration": [CALIBRATE.start, CALIBRATE.stop - 1],
        "test": asdict(TEST), "timing": "focus policy calls only, legal actions excluded",
        "model": "13 standardized features, binary logistic regression, intercept recalibrated",
        "epochs": bid_model.EPOCHS, "learning_rate": bid_model.LEARNING_RATE, "l2": bid_model.L2,
        "thresholds": list(bid_model.THRESHOLDS),
        "target": "V2 landlord win in forced 1-point contract, before bottom reveal",
        "primary": "V3 vs V2 with two Guard players; lower paired CI > 0 for both endpoints",
        "win": "team win credit 1, draw 0.5, loss 0", "net": "focus seat settlement",
        "ci": "average the three paired differences per seed; mean +/- 1.96 SE across seeds",
        "runtime": "experimental only; keep standard V2 regardless of result",
    }


def match(seed, seat, version, model, prior=None, rerun=False):
    state = rules.deal(seed)
    moves, times = [], []
    offer = None
    while state.turn is not None:
        view = state.actor()
        if prior is not None and not rerun:
            i = prior["moves"][len(moves)]
        elif view.seat == seat:
            start = perf_counter_ns()
            i = bid_model.choose(view, model) if version == "v3" else player.choose(view, "v2")
            times.append(perf_counter_ns() - start)
        else:
            i = player.choose(view, TEST.opponent)
        if view.seat == seat and view.landlord is None:
            offer = view.actions[i].rank
        moves.append(i)
        state = state.step(i)
    record = {"moves": moves, "landlord": state.landlord, "winner": state.winner, "offer": offer,
              "scores": rules.settle(state)["scores"],
              "decision_ns": prior["decision_ns"] if prior is not None else times}
    if sum(record["scores"]) or len(record["decision_ns"]) != sum(p == seat for p, _ in state.history):
        raise ValueError("settlement or timing mismatch")
    return record


def evaluate(save=False, rerun=False):
    if LOCK.read_text() != arena._dump(protocol()):
        raise ValueError("frozen inputs changed")
    model = json.loads(MODEL.read_text())
    old = [] if save else list(map(json.loads, MATCHES.read_text().splitlines()))
    rows = []
    for seed, seat, opponent, arms in TEST.keys():
        existing = None if save else old[len(rows)]["arms"]
        result = {v: match(seed, seat, v, model, existing[v] if existing else None, rerun)
                  for v in arms}
        if result["v2"]["offer"] == result["v3"]["offer"] and result["v2"]["moves"] != result["v3"]["moves"]:
            raise ValueError("same bid must produce an identical game")
        rows.append({"seed": seed, "seat": seat, "opponent": opponent, "arms": result})
    log = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    report = arena.summarize(rows, TEST)
    report["sha256"] = sha256(log.encode()).hexdigest()
    report["offers_changed"] = sum(r["arms"]["v2"]["offer"] != r["arms"]["v3"]["offer"] for r in rows)
    for v, m in report["results"].items():
        m["landlord_games"] = sum(r["arms"][v]["landlord"] == r["seat"] for r in rows)
    challenger = report["results"]["v3"]
    report["passed"] = all(challenger[x]["ci95"][0] > 0 for x in ("win_change", "net_change"))
    summary = arena._dump(report)
    if save:
        write_once(MATCHES, log)
        write_once(REPORT, summary)
    elif log != MATCHES.read_text() or summary != REPORT.read_text():
        raise ValueError("mismatch in replay or paired results")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "freeze", "test", "check", "rerun"):
        cmd.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if not (TRAIN.stop <= CALIBRATE.start and CALIBRATE.stop <= TEST.first_seed):
        raise ValueError("new experiment requires disjoint splits")
    if args.train:
        training(save=True)
    elif args.freeze:
        write_once(LOCK, arena._dump(protocol()))
    elif args.test:
        evaluate(save=True)
    else:
        training(rerun=args.rerun)
        evaluate(rerun=args.rerun)


if __name__ == "__main__":
    main()
