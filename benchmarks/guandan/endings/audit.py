"""One common-state decision audit; no game wins are inferred from this sample."""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.frontier import external
from benchmarks.guandan.tempo.match import protocol as v5_protocol
from engines.guandan import endgame, policy, tempo
from projects.guandan.game import deal
from research.guandan.certificates import reference
from research.guandan.mixed import solve as solve_mixed

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "protocol.json"
TRACE = HERE / "positions.jsonl"
REPORT = HERE / "audit.json"
PLAN = {
    "first": 84760001, "deals": 260, "level": "2 + offset % 13",
    "source": "V2 self-play, first deals only",
    "cases": "all >=2 actions, duel <=8 and opposing teams took first/second, or partner first with 3 live <=7",
    "objective": "duel signed points at optimal play, hidden deterministic worst-case signed points",
    "agents": ["V2", "V5", "AI7", "DanZero", "DanLM"],
    "metric": "exact best guaranteed points minus chosen, per eligible decision",
    "bootstrap": {"first": 493177, "replicates": 4000, "unit": "deal including all eligible positions"},
}


def protocol():
    prior = HERE.parent / "tempo/protocol.json"
    if json.loads(prior.read_text())["definition"] != v5_protocol():
        raise ValueError("V5 has changed")
    files = (prior, HERE / "audit.py", run.ROOT / "research/guandan/certificates.py",
             run.ROOT / "research/guandan/mixed.py")
    return dict(plan=PLAN, hashes={str(p.relative_to(run.ROOT)): run.digest(p) for p in files})


def cases():
    for i in range(PLAN["deals"]):
        seed, level = PLAN["first"] + i, 2 + i % 13
        state = deal(seed, level)
        while state.turn is not None:
            obs = state.observe()
            count = sum(obs.counts)
            if len(obs.moves) >= 2:
                if len(obs.order) == 2 and obs.order[0] % 2 != obs.order[1] % 2 and count <= 8:
                    yield seed, state, "duel"
                elif obs.order == (obs.seat ^ 2,) and count <= 7:
                    yield seed, state, "hidden"
            state = state.play(policy.choose(obs))


def evaluate(saved=None):
    players = {"V2": policy.choose, "V5": tempo.choose}
    if saved is None:
        players.update(AI7=external.AI7(), DanZero=external.DanZero(), DanLM=external.DanLM())
    rows = []
    for seed, state, kind in cases():
        obs = state.observe()
        cert = endgame.solve(obs) if kind == "duel" else endgame.security(obs)
        # Independent explicit enumeration with a common public policy, for
        # every action, even if the fast solver would run out of budget.
        values, worlds = reference(state)
        if cert and cert.values != values:
            raise ValueError("public security values differ from explicit allocation tree")
        mixed = solve_mixed(obs) if kind == "hidden" else None
        if mixed and mixed.value < max(values):
            raise ValueError("mixed strategies must include pure strategies")
        actions = {name: actor(obs) for name, actor in players.items()}
        if saved is not None:
            for name in PLAN["agents"]:
                if name not in actions:
                    actions[name] = saved[len(rows)]["choices"][name]
        if any(type(i) is not int or i < 0 or i >= len(values) for i in actions.values()):
            raise ValueError("illegal proposal")
        rows.append(dict(seed=seed, level=obs.level, step=1+len(obs.history), seat=obs.seat,
                         kind=kind, allocations=worlds, values=list(values), choices=actions,
                         solver_finished=cert is not None, mixed=str(mixed.value) if mixed else None))
    return rows


def stats(rows):
    rng = Random(PLAN["bootstrap"]["first"])
    result = {}
    for kind in ("duel", "hidden"):
        subset = [r for r in rows if r["kind"] == kind]
        groups = [[0] * (1 + len(PLAN["agents"])) for _ in range(PLAN["deals"])]
        misses = dict.fromkeys(PLAN["agents"], 0)
        for r in subset:
            row = groups[r["seed"] - PLAN["first"]]
            row[0] += 1
            for j, name in enumerate(PLAN["agents"], 1):
                loss = max(r["values"]) - r["values"][r["choices"][name]]
                row[j] += loss
                misses[name] += loss > 0
        samples = {name: [] for name in PLAN["agents"]}
        for _ in range(PLAN["bootstrap"]["replicates"]):
            totals = list(map(sum, zip(*rng.choices(groups, k=len(groups)), strict=True)))
            if totals[0]:
                for name, total in zip(PLAN["agents"], totals[1:], strict=True):
                    samples[name].append(total / totals[0])
        summary = {}
        for j, name in enumerate(PLAN["agents"], 1):
            values = sorted(samples[name])
            k = len(values) // 40
            total = sum(row[j] for row in groups)
            summary[name] = dict(suboptimal=misses[name], total_loss=total,
                                 mean_loss=total / len(subset), ci95=[values[k], values[-k-1]])
        result[kind] = dict(positions=len(subset), decisions=sum(len(r["values"]) for r in subset),
                            source_deals=sum(g[0] > 0 for g in groups),
                            allocations=sum(r["allocations"] for r in subset),
                            solved=sum(r["solver_finished"] for r in subset),
                            mixed_solved=sum(bool(r["mixed"]) for r in subset),
                            mixed_gain=sum(bool(r["mixed"]) and r["mixed"] != str(max(r["values"]))
                                           for r in subset), agents=summary)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "run", "check", "rerun"])
    args = parser.parse_args()
    if args.command == "freeze":
        if REPORT.exists() or TRACE.exists():
            raise FileExistsError("results exist")
        run.write_json(FREEZE, dict(utc=datetime.now(timezone.utc).isoformat(), definition=protocol()))
        return
    if json.loads(FREEZE.read_text())["definition"] != protocol():
        raise ValueError("frozen audit differs")
    if args.command == "run":
        if REPORT.exists() or TRACE.exists():
            raise FileExistsError("use check or rerun")
        then = perf_counter()
        rows = evaluate()
        elapsed = perf_counter() - then
        with TRACE.open("x") as output:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=output)
        result = dict(python=platform.python_version(), machine=platform.machine(),
                      wall_s=round(elapsed, 3), digest=run.digest(TRACE), stats=stats(rows))
        run.write_json(REPORT, result)
        print(json.dumps(result, indent=2))
        return
    report = json.loads(REPORT.read_text())
    if report["digest"] != run.digest(TRACE):
        raise ValueError("trace digest differs")
    saved = [json.loads(line) for line in TRACE.read_text().splitlines()]
    if evaluate(saved if args.command == "check" else None) != saved or stats(saved) != report["stats"]:
        raise ValueError("replay differs")
    print(args.command, len(saved), "positions verified")


if __name__ == "__main__":
    main()
