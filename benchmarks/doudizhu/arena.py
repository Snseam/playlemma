"""Same-deal, three-seat, single-policy substitution experiment. No external assets."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter_ns

from engines.doudizhu import player
from projects.doudizhu import rules

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Block:
    opponent: str
    reference: str
    challengers: tuple[str, ...]
    first_seed: int
    deals: int

    def keys(self):
        for seed in range(self.first_seed, self.first_seed + self.deals):
            for seat in range(3):
                strategies = (self.reference, *self.challengers)
                k = (seed + seat) % len(strategies)
                yield seed, seat, self.opponent, strategies[k:] + strategies[:k]


DESIGN = {
    "development": (Block("v0", "v0", ("v1",), 340001, 96),
                    Block("v1", "v1", ("v2-pass", "v2"), 340001, 96)),
    "acceptance": (Block("guard", "v1", ("v0", "v2"), 93000001, 512),),
}


def protocol():
    return {
        "rules": rules.VERSION, "design": {stage: [asdict(b) for b in blocks]
                                          for stage, blocks in DESIGN.items()},
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in
                   (Path(rules.__file__), Path(player.__file__), Path(__file__))},
        "primary": "acceptance v2 - v1; both paired 95% CI lower limits must exceed zero",
        "endpoints": "focus-seat team win credit (draw=0.5) and settlement points per game",
        "ci": "average 3 paired seat differences per seed, then mean +/- 1.96 * SE across seeds",
        "timer": "perf_counter_ns around focus policy only, excludes legal moves and JSON",
    }


def _dump(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def battle(seed, focus, opponent, version, saved=None, recompute=False, verbose=False):
    state = rules.deal(seed)
    trace, timings = [], []
    while state.turn is not None:
        actor = state.actor()
        policy = version if actor.seat == focus else opponent
        if saved is None or recompute:
            start = perf_counter_ns()
            action = player.choose(actor, policy)
            if actor.seat == focus:
                timings.append(perf_counter_ns() - start)
        else:
            action = saved["moves"][len(trace)]
        if verbose:
            move = actor.actions[action]
            print(len(trace), "座位", actor.seat, move.label, *rules.cards(move.cards))
        trace.append(action)
        state = state.step(action)
    scores = rules.settle(state)["scores"]
    if sum(scores):
        raise ValueError("non-zero settlement")
    row = {"moves": trace, "landlord": state.landlord, "winner": state.winner, "scores": scores,
           "decision_ns": timings if saved is None else saved["decision_ns"]}
    if saved is not None:
        if row != saved or len(row["decision_ns"]) != sum(s == focus for s, _ in state.history):
            raise ValueError(f"mismatch at {(seed, focus, opponent, version)}")
    if verbose:
        print(rules.settle(state))
    return row


def _interval(values):
    avg = fmean(values)
    half = 1.96 * stdev(values) / sqrt(len(values))
    return {"mean": round(avg, 6), "ci95": [round(avg - half, 6), round(avg + half, 6)]}


def _metrics(arm, seat):
    points = arm["scores"][seat]
    return ((1 if points > 0 else 0 if points < 0 else 0.5), points)


def summarize(rows, block: Block):
    reports = {}
    for version in (block.reference, *block.challengers):
        arms = [row["arms"][version] for row in rows]
        times = sorted(t for a in arms for t in a["decision_ns"])
        delta = defaultdict(list)
        values = []
        for arm, row in zip(arms, rows):
            seat = row["seat"]
            x = _metrics(arm, seat)
            y = _metrics(row["arms"][block.reference], seat)
            values.append(x)
            delta[row["seed"]].append((x[0] - y[0], x[1] - y[1]))
        if len(delta) != block.deals or any(len(g) != 3 for g in delta.values()):
            raise ValueError("incomplete seat rotations")
        report = {
            "games": len(arms), "wins": sum(x[1] > 0 for x in values),
            "draws": sum(x[1] == 0 for x in values),
            "win_credit": round(fmean(x[0] for x in values), 6),
            "net": round(fmean(x[1] for x in values), 6),
            "decisions": len(times), "mean_us": round(fmean(times) / 1000, 3),
            "p95_us": round(times[ceil(len(times) * 0.95) - 1] / 1000, 3),
        }
        if version != block.reference:
            for i, name in enumerate(("win_change", "net_change")):
                report[name] = _interval([fmean(x[i] for x in g) for g in delta.values()])
        reports[version] = report
    return {"opponents": block.opponent, "reference": block.reference, "deals": block.deals,
            "results": reports}


def run(stage, write=False, rerun=False):
    if stage == "acceptance" and (HERE / "protocol.json").read_text() != _dump(protocol()):
        raise ValueError("frozen inputs changed")
    log = HERE / f"{stage}.jsonl"
    summary = HERE / f"{stage}.json"
    stored = iter(()) if write else iter(log.read_text().splitlines())
    output = []
    result = {"blocks": []}
    for block in DESIGN[stage]:
        rows = []
        for seed, seat, opponent, versions in block.keys():
            old = None if write else json.loads(next(stored))
            row = {"seed": seed, "seat": seat, "opponent": opponent,
                   "arms": {name: battle(seed, seat, opponent, name,
                                         old["arms"][name] if old else None, rerun)
                            for name in versions}}
            if old is not None and row != old:
                raise ValueError("wrong episode or policy")
            rows.append(row)
            if write:
                output.append(json.dumps(row, separators=(",", ":")) + "\n")
        result["blocks"].append(summarize(rows, block))
    if next(stored, None) is not None:
        raise ValueError("unexpected extra episodes")
    if write:
        log.write_text("".join(output))
    result["log_sha256"] = sha256(log.read_bytes()).hexdigest()
    if stage == "acceptance":
        main = result["blocks"][0]["results"]["v2"]
        result["passed"] = all(main[k]["ci95"][0] > 0 for k in ("win_change", "net_change"))
    if write:
        summary.write_text(_dump(result))
    elif summary.read_text() != _dump(result):
        raise ValueError("archived statistics disagree with games")
    print(stage, _dump(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--write", choices=DESIGN)
    cmd.add_argument("--freeze", action="store_true")
    cmd.add_argument("--check", action="store_true")
    cmd.add_argument("--rerun", action="store_true")
    cmd.add_argument("--replay", nargs=4, metavar=("SEED", "SEAT", "OPPONENT", "VERSION"))
    args = parser.parse_args()
    if args.freeze:
        # New protocols need a fresh evaluation set, never overwrite a previous one.
        with (HERE / "protocol.json").open("x") as f:
            f.write(_dump(protocol()))
    elif args.write:
        run(args.write, write=True)
    elif args.replay:
        seed, seat, opponent, version = args.replay
        for stage in DESIGN:
            for line in (HERE / f"{stage}.jsonl").read_text().splitlines():
                row = json.loads(line)
                if (row["seed"], row["seat"], row["opponent"]) == (int(seed), int(seat), opponent):
                    battle(int(seed), int(seat), opponent, version, row["arms"][version], verbose=True)
                    return
        parser.error("no such game")
    else:
        for stage in DESIGN:
            run(stage, rerun=args.rerun)


if __name__ == "__main__":
    main()
