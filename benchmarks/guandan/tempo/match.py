"""V5: one fresh fixed schedule, sharing the V4 replay/statistics engine."""
import argparse
import json
import platform
from time import perf_counter
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.guandan import run
from benchmarks.guandan.frontier import match as frontier
from engines.guandan import tempo

HERE = Path(__file__).resolve().parent
PLAN = {
    "development": [84400001, 84400213],
    "first_seed": 84660001,
    "level": "2 + offset % 13",
    "games_per_deal": 2,
    "deals": {"V5-V4": 390, "V5-AI7": 520, "V5-DanZero": 260, "V5-DanLM": 104},
    "primary": "V5-AI7: points > 0 AND wins > 0.5 for both marginal 95% lower bounds",
    "external_success": "same as primary for each other opponent, exploratory",
    "bootstrap": run.PLAN["bootstrap"],
}


def protocol():
    original = frontier.HERE / "protocol.json"
    if json.loads(original.read_text())["definition"] != frontier.protocol():
        raise ValueError("V4 inputs changed")
    paths = [original, run.ROOT / "engines/guandan/tempo.py", HERE / "match.py"]
    return dict(plan=PLAN, sha256={str(p.relative_to(run.ROOT)): run.digest(p) for p in paths})


def play(pair, command):
    trace, stats = HERE / f"{pair}.jsonl", HERE / f"{pair}.json"
    schedule = [(pair, PLAN["first_seed"] + i, 2 + i % 13, side)
                for i in range(PLAN["deals"][pair]) for side in range(2)]
    if command != "check":
        frontier.setup(pair)
        run.PLAYERS["V5"] = tempo.choose
    if command == "run":
        if trace.exists() or stats.exists():
            raise FileExistsError("protected evidence; use rerun")
        start = datetime.now(timezone.utc)
        t = perf_counter()
        rows = [run.game(*case) for case in schedule]
        elapsed = perf_counter() - t
        with trace.open("x") as output:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=output)
        results = run.summarize(rows)[pair]
        run.write_json(stats, dict(started_utc=start.isoformat(), python=platform.python_version(),
                                   machine=platform.machine(), wall_s=round(elapsed, 3),
                                   digest=run.digest(trace), stats=results))
        print(pair, results, flush=True)
        return
    report = json.loads(stats.read_text())
    if report["digest"] != run.digest(trace):
        raise ValueError("trace changed")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for row, case in zip(rows, schedule, strict=True):
        result = run.game(*case, replay=row["moves"] if command == "check" else None)
        if any(row[k] != result[k] for k in result.keys() - {"policy_ns"}):
            raise ValueError(f"result differs: {case}")
        if len(row["policy_ns"]) != 2 or min(row["policy_ns"]) <= 0:
            raise ValueError("missing timings")
    if report["stats"] != run.summarize(rows)[pair]:
        raise ValueError("summary differs")
    print(command, pair, len(rows), "games verified", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "run", "check", "rerun"])
    parser.add_argument("--pair", choices=list(PLAN["deals"]))
    args = parser.parse_args()
    freeze = HERE / "protocol.json"
    if args.command == "freeze":
        if any(HERE.glob("*.jsonl")):
            raise FileExistsError("already evaluated")
        run.write_json(freeze, dict(utc=datetime.now(timezone.utc).isoformat(), definition=protocol()))
        return
    if protocol() != json.loads(freeze.read_text())["definition"]:
        raise ValueError("V5 inputs changed")
    for pair in ([args.pair] if args.pair else PLAN["deals"]):
        play(pair, args.command)


if __name__ == "__main__":
    main()
