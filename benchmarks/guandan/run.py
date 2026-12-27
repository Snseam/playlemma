"""Run, audit or replay the single-process GD108 paired arena."""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter_ns

from engines.guandan.policy import choose, greedy
from projects.guandan.cards import RANKS, show
from projects.guandan.game import RULES, deal
from .opponent import reserve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = (
    "projects/guandan/cards.py", "projects/guandan/game.py", "engines/guandan/search.py",
    "engines/guandan/policy.py", "benchmarks/guandan/opponent.py", "benchmarks/guandan/run.py",
)
PROTOCOL = HERE / "protocol.json"
PLAN = {
    "rules": RULES, "level": "2 + (seed - start) % 13", "sides": [0, 1],
    "dev": {"start": 46001, "seeds": 65, "matches": ["V1-V0", "V2-V1", "V2-reserve"]},
    "holdout": {"start": 84260001, "seeds": 260, "matches": ["V2-V1", "V2-reserve"]},
    "primary_endpoint": "V2-V1 mean signed upgrade points per game, lower 95% CI > 0",
    "bootstrap": {"seed": 12341, "replicates": 4000, "unit": "one deal, both assignments"},
}
PLAYERS = {"V0": greedy, "V1": lambda obs: choose(obs, "fast"), "V2": choose, "reserve": reserve}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def protocol():
    return {"plan": PLAN, "sha256": {p: digest(ROOT / p) for p in SOURCES}}


def schedule(split):
    group = PLAN[split]
    for pair in group["matches"]:
        for offset in range(group["seeds"]):
            seed = group["start"] + offset
            for side in PLAN["sides"]:
                yield pair, seed, 2 + offset % 13, side


def game(pair, seed, level, side, *, replay=None, display=False):
    players = pair.split("-")
    state = deal(seed, level)
    trace = []
    ns = [0, 0]
    decisions = [0, 0]
    if display:
        print(f"{pair} · 种子 {seed} · 打 {RANKS[level]} · 首方队伍座位 {side+1}、{side+3}")
    while state.turn is not None:
        obs = state.observe()
        team = (obs.seat % 2) ^ side
        if replay is None:
            actor = PLAYERS[players[team]]
            start = perf_counter_ns()
            action = actor(obs)
            ns[team] += perf_counter_ns() - start
        else:
            action = replay[len(trace)]
        decisions[team] += 1
        if display:
            m = obs.moves[action]
            print(f"{len(trace)+1:3}  {obs.seat+1}号  {m.label()} {' '.join(show(m.cards))}")
        state = state.play(action)
        trace.append(action)
    if display:
        print("头游至末游", [i+1 for i in state.order], "首方净级分", state.scores[side])
    return dict(pair=pair, seed=seed, level=level, side=side, order=list(state.order),
                net=state.scores[side], moves=trace, decisions=decisions, policy_ns=ns)


def interval(rows):
    # Resample deals, preserving both assignments. Do not bootstrap seats or
    # game decisions as independent observations.
    grouped = [((a["net"] + b["net"]) / 2, ((a["net"] > 0) + (b["net"] > 0)) / 2)
               for a, b in zip(rows[::2], rows[1::2], strict=True)]
    config = PLAN["bootstrap"]
    rng = Random(config["seed"])
    n = len(grouped)
    samples = [[], []]
    for _ in range(config["replicates"]):
        batch = rng.choices(grouped, k=n)
        for metric in range(2):
            samples[metric].append(sum(x[metric] for x in batch) / n)
    answer = {}
    for i, label in enumerate(("net", "win")):
        values = sorted(samples[i])
        k = len(values) // 40
        answer[label] = {"mean": mean(x[i] for x in grouped), "ci95": [values[k], values[-k-1]]}
    return answer


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["pair"], []).append(row)
    summary = {}
    for pair, group in groups.items():
        stats = interval(group)
        stats["games"] = len(group)
        stats["deals"] = len(group) // 2
        stats["policy_us_per_action"] = {
            actor: round(sum(g["policy_ns"][i] for g in group) /
                         sum(g["decisions"][i] for g in group) / 1000, 3)
            for i, actor in enumerate(pair.split("-"))
        }
        summary[pair] = stats
    return summary


def paths(split):
    return HERE / f"{split}.jsonl", HERE / f"{split}.json"


def record(split):
    trace, report = paths(split)
    if trace.exists() or report.exists():
        raise FileExistsError("现有结果受保护。可用 rerun 在内存中重新对局核对。")
    if split == "holdout":
        verify_freeze()
    started = datetime.now(timezone.utc)
    t = perf_counter_ns()
    rows = [game(*case) for case in schedule(split)]
    elapsed = (perf_counter_ns() - t) / 1e9
    with trace.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    report_data = dict(split=split, started_utc=started.isoformat(), wall_s=round(elapsed, 4),
                       python=platform.python_version(), machine=platform.machine(),
                       sha256=digest(trace), summary=summarize(rows))
    write_json(report, report_data)
    print(json.dumps(report_data, indent=2))


def verify_freeze():
    frozen = json.loads(PROTOCOL.read_text())
    if frozen["protocol"] != protocol() or frozen["dev"] != digest(paths("dev")[1]):
        raise ValueError("代码、赛制或开发赛结果与冻结记录不一致")


def verify(split, *, rerun=False):
    trace, report = paths(split)
    meta = json.loads(report.read_text())
    if digest(trace) != meta["sha256"] or meta["split"] != split:
        raise ValueError("牌谱摘要不匹配")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for case, row in zip(schedule(split), rows, strict=True):
        actual = game(*case, replay=None if rerun else row["moves"])
        for key in actual.keys() - {"policy_ns"}:
            if actual[key] != row[key]:
                raise ValueError(f"{case} 的 {key} 与存档不符")
        if len(row["policy_ns"]) != 2 or min(row["policy_ns"]) <= 0:
            raise ValueError("计时数据缺失")
    if summarize(rows) != meta["summary"]:
        raise ValueError("统计量不匹配")
    print(split, "verified", len(rows), "games", "(policies)" if rerun else "(traces)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "freeze", "holdout", "check", "rerun", "replay"))
    parser.add_argument("--row", type=int, default=1, help="1-based row in holdout.jsonl")
    args = parser.parse_args()
    if args.command in ("dev", "holdout"):
        record(args.command)
    elif args.command == "freeze":
        if paths("holdout")[0].exists():
            raise ValueError("已有验收牌谱，禁止事后冻结")
        write_json(PROTOCOL, dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                                  protocol=protocol(), dev=digest(paths("dev")[1])))
    elif args.command == "replay":
        verify_freeze()
        rows = paths("holdout")[0].read_text().splitlines()
        if not 1 <= args.row <= len(rows):
            parser.error("无效行号")
        row = json.loads(rows[args.row-1])
        game(row["pair"], row["seed"], row["level"], row["side"], replay=row["moves"], display=True)
    else:
        verify_freeze()
        for split in ("dev", "holdout"):
            verify(split, rerun=args.command == "rerun")


if __name__ == "__main__":
    main()
