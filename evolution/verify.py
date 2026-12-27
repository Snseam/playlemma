"""Read back the ledger, scores, clock samples and promotion evidence before use."""
from collections import Counter
from pathlib import Path
from random import Random
import tempfile

import numpy as np

from . import cycle, gate, history, league, policies, runtime, store, train
from .store import read, digest

# The first field campaign stored tied counterexamples in the seeded execution
# order. Support that archived coordinator for read-only audits, never staging.
FIELD_V1 = "0a30ce3850feb68e132015fbb2568bab86c4b42f9bda4b6cbdcaa4999ac85f9d"


def same(actual, expected, name):
    if digest(actual) != digest(expected):
        raise ValueError(f"verification failed: {name}")


def chunks(folder):
    rows = []
    for path in sorted(folder.glob("*.json")):
        if path.stem != f"{len(rows):07d}":
            raise ValueError("missing shard")
        shard = read(path)
        same(digest(shard["data"]), shard["digest"], path.name)
        rows.extend(shard["data"])
    return rows


def clock_stats(clock, limits):
    timing = {}
    for v, samples in clock["samples"].items():
        data = np.asarray(samples, dtype=float)
        if data.ndim != 2 or data.shape[1] != 2 or not len(data) or not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("invalid timing sample")
        cpu, wall = data.T
        timing[v] = dict(cpu_ms=float(cpu.mean()), wall_ms=float(wall.mean()),
                         p95_ms=float(np.percentile(wall, 95)), p99_ms=float(np.percentile(wall, 99)),
                         count=len(data), errors=0, timeouts=int(sum(wall > limits["step_ms"])))
    same(timing, clock["stats"], "clock stats")
    return timing


def check(home, folder, *, refit=False, rerun=0):
    plan, freeze, fit, report, clock = [read(folder / (key + ".json"))
                                       for key in ("plan", "freeze", "fit", "report", "clock")]
    if (folder / "done.json").exists():
        same(read(folder/"done.json"), dict(report=digest(report)), "journal")
    expected_protocol = cycle.protocol()
    original = plan["protocol"]["code"]["cycle"] == FIELD_V1
    if original:
        expected_protocol["code"]["cycle"] = FIELD_V1
    same(plan["protocol"], expected_protocol, "protocol")
    index = plan["round"]
    if index < 1 or folder.name != f"{index:06d}":
        raise ValueError("wrong round folder")
    previous = read(folder.parent / f"{index-1:06d}" / "report.json") if index > 1 else None
    same(plan["previous"], digest(previous) if previous else None, "parent journal")
    same(plan["history"], read(home/"history.json")["rows_sha256"], "prior index")
    control, parent, opponents = (plan[k] for k in ("control", "parent", "opponents"))
    versions = fit["versions"]
    for key in set([control, parent, *opponents, *versions.values()]) - set(policies.BUILTINS):
        policies.config(home, key)
    same(train.propose(previous, plan["source"], policies.config(home, parent)), plan["recipe"], "recipe")
    same(plan["external"], cycle._inputs(home, [], plan["external"]), "arena ledger")
    if any(not row["research"] or not row["training"] or row["practice"] for row in plan["external"]):
        raise ValueError("permissions")
    def allocated(label, seeds):
        same(len(seeds), plan["counts"].get(label, plan["counts"]["batch"]), "sample count")
        store.assert_allocation(home, folder.name + ":" + label, seeds)
        same(history.overlaps(home, seeds), [], "historical overlap")
    train_rows = chunks(folder/"train")
    allocated("train", [r["seed"] for r in train_rows])
    seats = Counter()
    steps = 0
    for row in train_rows:
        seed = row["seed"]
        mixed = ["pure", "pure", "strict", "strict", control, parent, "specialist"]
        same(row["versions"], Random(seed ^ 0xDA217).choices(mixed, k=2), "self-play assignment")
        steps += league.check_game(seed, row["game"], 0)
        seats.update(row["versions"])
    training = dict(deals=len(train_rows), games=len(train_rows), steps=steps, digest=digest(train_rows),
                    seats=dict(seats))
    if refit:
        # Refitting must neither write to nor repair the deployed registry.
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td)
            if parent != "deep":
                policies.register(scratch, policies.config(home, parent))
            same(train.train(scratch, train_rows, plan["external"], parent, plan["recipe"]), fit, "refit")
    def match(label, arms):
        rows = chunks(folder/label)
        seeds = [r["seed"] for r in rows]
        allocated(label, seeds)
        info = league.verify(rows, seeds, arms, opponents, label)
        for r in rows[:rerun]:
            same(league._pair((home, r["seed"], label, arms, opponents, cycle.LIMITS)), r, "policy replay")
        return rows, dict(info, digest=digest(rows))
    order = ("model", "search", "joint", "free", "shuffle", "no_teacher", "no_guard")
    arms = list(dict.fromkeys([control, parent, *(versions[a] for a in order if a in versions)]))
    rows, dev_info = match("dev", arms)
    dev = gate.summarize(rows, control=control)
    chosen = cycle.select(dev, versions, freeze["blocked"])
    candidate = chosen["key"]
    if candidate in (control, parent):
        raise ValueError("duplicate snapshot")
    if original:
        for row in rows:
            jobs = [(arm, op) for arm in arms for op in opponents]
            Random(row["seed"] ^ 0xB027).shuffle(jobs)
            data = row["games"][candidate]
            row["games"][candidate] = {o:data[o] for a,o in jobs if a == candidate}
    faults = cycle.cases(rows, control, candidate, execution_order=original)
    same(freeze, dict(plan=digest(plan), fit=digest(fit), training=training, dev_info=dev_info,
                      dev=digest(dev), blocked=freeze["blocked"], selected=chosen, cases=faults), "freeze")
    with store.registry(home) as db:
        attempt = db.execute("SELECT id FROM attempts WHERE lock=?", (digest(freeze),)).fetchone()
    if not attempt:
        raise ValueError("missing attempt")
    allocated("timing", clock["seeds"])
    timing = clock_stats(clock, cycle.LIMITS)
    same(sorted(timing), sorted({"deep", "specialist", control, candidate}), "clock actors")
    expected = sum(1 for _ in league.views(clock["seeds"])) - 1
    if any(t["count"] != expected for t in timing.values()):
        raise ValueError("wrong timing population")
    blind, sizes = [], {}
    for label in ("A", "B"):
        records, sizes[label] = match(label, [control, candidate])
        blind.extend(records)
    confirm = gate.summarize(blind, control=control)
    verdict = gate.judge(blind, candidate=candidate, control=control, opponents=opponents,
                         attempt=attempt[0], deals_per_batch=plan["counts"]["batch"],
                         timing=timing, limits=cycle.LIMITS)
    expected = dict(round=index, trigger=plan["trigger"]["reason"], start=plan["start"], end=report["end"],
                    control=control, parent=parent, recipe=plan["recipe"], selected=chosen,
                    external=[r["id"] for r in plan["external"]], fit=fit, training=training,
                    freeze=digest(freeze), cases=faults, dev_info=dev_info, dev=dev, sizes=sizes,
                    confirm=confirm, timing=timing, clock=digest(clock), verdict=verdict)
    same(report, expected, "report")
    stats = [training, dev_info, *sizes.values()]
    return dict(round=index, report=digest(expected), candidate=candidate, control=control,
                passed=verdict["passed"], refit=refit, rerun_per_phase=rerun,
                **{key:sum(d[key] for d in stats) for key in ("deals", "games", "steps")})


def verify(home, *, refit=False, rerun=0):
    if rerun < 0:
        raise ValueError("negative replay count")
    with store.coordinator(home):
        same(history.prepare(home), read(home/"history.json"), "history")
        policies.prepare()
        results = []
        used = set()
        for f in cycle.rounds(home):
            plan = read(f/"plan.json")
            ids = [r["id"] for r in plan["external"]]
            if used.intersection(ids) or len(ids) != len(set(ids)):
                raise ValueError("arena event reused")
            used.update(ids)
            results.append(check(home, f, refit=refit, rerun=rerun))
        return results


def release(home, folder):
    """Called inside the coordinator lock. No user-supplied verdict or candidate."""
    if folder != cycle.rounds(home)[-1]:
        raise ValueError("stale release")
    same(read(folder/"plan.json")["protocol"], cycle.protocol(), "current release protocol")
    same(history.prepare(home), read(home/"history.json"), "history")
    result = check(home, folder, refit=True, rerun=1)
    if result["passed"] is not True:
        raise ValueError("candidate did not pass confirmation")
    status = runtime.status(home)
    if status["report_id"] == result["report"]:
        return status
    runtime.stage(home, candidate=result["candidate"], expected=result["control"],
                  report_id=result["report"], passed=result["passed"])
    return runtime.status(home)
