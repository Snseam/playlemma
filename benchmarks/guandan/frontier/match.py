"""One frozen paired run. Separate the independent engine from noncommercial overlays."""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from benchmarks.guandan import run
from engines.guandan.structure import choose, prior
from .external import AI7, DanLM, DanZero, FILES
from .plus import Plus

HERE = Path(__file__).resolve().parent
PLAN = {
    "development": [84400001, 84400213],
    "first_seed": 84560001,
    "level": "2 + offset % 13",
    "games_per_deal": 2,
    "deals": {"V4-V2": 390, "V4-V3": 390, "V4-AI7": 260, "V4-DanZero": 260,
              "V4-DanLM": 104, "Plus-DanZero": 156, "Plus-DanLM": 156},
    "primary": "V4-V2 lower 95% bound on average signed points > 0",
    "external_success": "both paired marginal 95% lower bounds: points > 0 AND wins > 0.5",
    "bootstrap": run.PLAN["bootstrap"],
}
SOURCES = ["benchmarks/guandan/v3/protocol.json", "engines/guandan/v3.json",
           "engines/guandan/endgame.py", "engines/guandan/structure.py",
           "benchmarks/guandan/frontier/external.py", "benchmarks/guandan/frontier/plus.py",
           "benchmarks/guandan/frontier/match.py", "research/guandan/danzero_check.py"]


def protocol():
    run.verify_freeze()
    if run.digest(run.ROOT / "engines/guandan/v3.json") != run.digest(run.HERE / "v3/model.json"):
        raise ValueError("V3 snapshot mismatch")
    paths = {*run.SOURCES, *SOURCES, "engines/guandan/rerank.py"}
    return dict(plan=PLAN, hashes={name: run.digest(run.ROOT / name) for name in sorted(paths)},
                upstream={name: list(meta) for name, meta in FILES.items()})


def freeze():
    if any(HERE.glob("*.jsonl")):
        raise ValueError("results already exist")
    from research.guandan.danzero_check import check
    dz = check()
    lm = DanLM().check()
    if dz["mismatches"] or not lm["decisions"]:
        raise ValueError("input mismatch")
    run.write_json(HERE / "protocol.json", dict(
        utc=datetime.now(timezone.utc).isoformat(), definition=protocol(), danzero=dz, danlm=lm))


def schedule(pair):
    for i in range(PLAN["deals"][pair]):
        for side in (0, 1):
            yield pair, PLAN["first_seed"]+i, 2+i%13, side


def setup(pair):
    run.PLAYERS.update(V3=prior(), V4=choose)
    for label, cls in (("AI7", AI7), ("DanZero", DanZero), ("DanLM", DanLM)):
        if label in pair or (label == "DanLM" and "Plus" in pair):
            if label not in run.PLAYERS:
                run.PLAYERS[label] = cls()
    if "Plus" in pair:
        run.PLAYERS["Plus"] = Plus(run.PLAYERS["DanLM"])


def play(pair, command):
    trace, stats = HERE / f"{pair}.jsonl", HERE / f"{pair}.json"
    if command != "check":
        setup(pair)
    if command == "run":
        if trace.exists() or stats.exists():
            raise FileExistsError("use rerun to verify frozen evidence")
        start = datetime.now(timezone.utc)
        t = perf_counter()
        rows = [run.game(*case) for case in schedule(pair)]
        elapsed = perf_counter()-t
        with trace.open("x") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        result = run.summarize(rows)[pair]
        run.write_json(stats, dict(started_utc=start.isoformat(), python=platform.python_version(),
                                   machine=platform.machine(), wall_s=round(elapsed, 3),
                                   digest=run.digest(trace), stats=result))
        print(pair, result, flush=True)
        return

    report = json.loads(stats.read_text())
    if report["digest"] != run.digest(trace):
        raise ValueError("corrupt match trace")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for row, case in zip(rows, schedule(pair), strict=True):
        actual = run.game(*case, replay=row["moves"] if command == "check" else None)
        if any(row[key] != actual[key] for key in actual.keys() - {"policy_ns"}):
            raise ValueError(f"match mismatch: {case}")
        if len(row["policy_ns"]) != 2 or min(row["policy_ns"]) <= 0:
            raise ValueError("missing timing data")
    if report["stats"] != run.summarize(rows)[pair]:
        raise ValueError("inconsistent summary")
    print(command, pair, len(rows), "games verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "run", "check", "rerun"])
    parser.add_argument("--pair", choices=list(PLAN["deals"]))
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        if json.loads((HERE / "protocol.json").read_text())["definition"] != protocol():
            raise ValueError("code or plan changed after freeze")
        for pair in ([args.pair] if args.pair else PLAN["deals"]):
            play(pair, args.command)
