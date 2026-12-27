"""One bounded, restartable league. Selection sees development, never A/B outcomes."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import platform
import sys
from time import monotonic, time

import numpy as np

from . import RULES, gate, history, league, policies, radar, runtime, store, train
from .store import digest, read, reserve, seal
from pp45.engine import deal
from pp45.player import View, label

LIMITS = dict(step_ms=5000, game_ms=30000, p95_ms=200, p99_ms=500,
              win_margin=.005, net_margin=.02, min_gain=.001)
COUNTS = dict(train=1024, dev=512, timing=32, batch=256)
ELIGIBLE = ("model", "search", "joint", "free")


def protocol():
    files = ("cycle", "gate", "policies", "league", "train", "store", "history")
    code = {f: sha256(Path(__file__).with_name(f+".py").read_bytes()).hexdigest() for f in files}
    return dict(code=code, engine=policies.engine_id(), rules=RULES, python=sys.version.split()[0],
                numpy=np.__version__, machine=platform.machine(), system=platform.platform(),
                limits=LIMITS, selection=list(ELIGIBLE), opponents="equal", draws=4000)


def rounds(home):
    return sorted((home / "rounds").glob("[0-9]*"))


def completed(home):
    return [read(p / "report.json") for p in rounds(home) if (p / "report.json").exists()]


def fresh(home, tag, size):
    """Replace an unissued draw only. Never replace a sealed block or an explicit seed."""
    for _ in range(32):
        try:
            return reserve(home, tag, size)
        except ValueError as error:
            if str(error) not in ("historical deal overlap", "duplicate seed or initial hands"):
                raise
    raise RuntimeError("too many collisions allocating fresh deals")


def _inputs(home, reports, requested):
    """Only inbox events backed by a referee deal may contribute training rows."""
    consumed = {key for report in reports for key in report["external"]}
    eligible = []
    with store.registry(home) as db:
        for row in requested:
            if row["id"] in consumed or not row["training"]:
                continue
            tag = db.execute("SELECT tag FROM draws WHERE seed=? AND hands=?",
                             (row["seed"], store.signature(row["seed"]))).fetchone()
            if not tag or not tag[0].startswith("arena:"):
                raise ValueError("external trajectory not in arena ledger")
            eligible.append(row)
    return eligible


def _source(home, reports):
    tried = {r["recipe"]["card"] for r in reports}
    cards = [c for c in radar.cards(home) if c["eligible"] and c["id"] not in tried]
    # Cover distinct mechanisms before repeating a family with a new revision.
    seen = [r["recipe"]["focus"] for r in reports]
    return min(cards, key=lambda c: (seen.count(c["knob"]), c["origin"] != "seed"), default=None)


def _plan(home, folder, reports, counts, jobs, signal, hist, auto_stage):
    if (folder / "plan.json").exists():
        plan = read(folder / "plan.json")
        if plan["protocol"] != protocol() or plan["history"] != hist["rows_sha256"]:
            raise ValueError("cannot resume with different code, history or environment")
        return plan
    current = runtime.status(home)
    control = current["champion"]
    previous = reports[-1] if reports else None
    parent = previous["selected"]["key"] if previous else control
    if parent in current["blocked"] or (previous and previous["control"] != control):
        parent = control
    card = _source(home, reports)
    recipe = train.propose(previous, card, policies.config(home, parent))
    opponents = list(dict.fromkeys(["deep", "specialist", control, current["previous"]]))
    opponents = [v for v in opponents if v and v not in current["blocked"]]
    if not {"deep", "specialist", control}.issubset(opponents):
        raise ValueError("quarantined benchmark")
    incoming = runtime.examples(home, limit=min(100, counts["train"] // 10))
    external = _inputs(home, reports, incoming)
    plan = dict(round=len(reports)+1, start=time(), trigger=signal, control=control,
                parent=parent, source=card, recipe=recipe, external=external, counts=counts,
                previous=digest(previous) if previous else None, opponents=opponents,
                history=hist["rows_sha256"], protocol=protocol(), jobs=jobs, auto_stage=auto_stage)
    seal(folder / "plan.json", plan)
    return plan


def select(dev, versions, blocked=()):
    # Never use any of the placebo arms for promotion. Tie order is fixed.
    def key(name):
        arm = versions[name]
        score = dev["weighted"][arm]
        worst = min(x["delta_net"]["mean"] for x in dev["arms"][arm].values())
        return score["delta_net"]["mean"], score["delta_win"]["mean"], worst
    names = [n for n in ELIGIBLE if versions[n] not in blocked]
    if not names:
        raise ValueError("no distinct candidate")
    name = max(names, key=key)
    v = versions[name]
    return dict(name=name, key=v, weighted=dev["weighted"][v])


def cases(rows, control, candidate, limit=4, *, execution_order=False):
    """Save only development counterexamples. The stored view contains no hidden cards."""
    result = []
    for row in rows:
        pairs = row["games"][candidate].items()
        for op, pair in pairs if execution_order else sorted(pairs):
            for seat, g in enumerate(pair):
                base = row["games"][control][op][seat]
                if base["steps"] == g["steps"]:
                    continue
                s = deal(row["seed"])
                for turn, (a, b) in enumerate(zip(base["steps"], g["steps"])):
                    v = View.from_state(s)
                    if a != b:
                        if seat != v.seat:
                            raise ValueError("opponent nondeterminism")
                        result.append(dict(deal_id=digest(row["seed"]), op=op, seat=seat, turn=turn,
                                           hand=list(v.hand), opp_n=v.opp_n, old=label(v.actions[a]),
                                           new=label(v.actions[b]), delta_net=g["score"]-base["score"],
                                           delta_win=int(g["winner"]==seat)-int(base["winner"]==seat)))
                        break
                    s = s.play(v.actions[a])
    return dict(changes=len(result), examples=sorted(result, key=lambda x:x["delta_net"])[:limit])


def _time(home, folder, plan, chosen, deadline):
    names = list(dict.fromkeys(["deep", "specialist", plan["control"], chosen]))
    seeds = fresh(home, folder.name + ":timing", plan["counts"]["timing"])
    path = folder / "clock.json"
    if not path.exists():
        stats, samples = league.measure(home, seeds, names, LIMITS, deadline)
        seal(path, dict(seeds=seeds, stats=stats, samples=samples))
    record = read(path)
    if record["seeds"] != seeds or set(names) != set(record["stats"]):
        raise ValueError("timing mismatch")
    return record


def _announce(index, stage):
    print(f"R{index:03d} {stage}", file=sys.stderr, flush=True)


def execute(home, folder, plan, deadline):
    counts, parent, control = plan["counts"], plan["parent"], plan["control"]
    opponents, index = plan["opponents"], plan["round"]
    def allocate(key):
        return fresh(home, folder.name + ":" + key, counts.get(key, counts["batch"]))

    _announce(index, f'{plan["trigger"]["reason"]} / {plan["recipe"]["focus"]} / self-play')
    with ProcessPoolExecutor(plan["jobs"]) as pool:
        data, training = train.selfplay(pool, home, folder/"train", allocate("train"), control,
                                       parent, LIMITS, deadline)
        fitted = train.train(home, data, plan["external"], parent, plan["recipe"])
        seal(folder/"fit.json", fitted)
        versions = fitted["versions"]
        arms = list(dict.fromkeys([control, parent, *versions.values()]))
        _announce(index, f'{fitted["train"]} positions / {len(arms)} development arms')
        rows, dev_info = league.matches(pool, home, folder/"dev", allocate("dev"), "dev",
                                        arms, opponents, LIMITS, deadline)
        dev = gate.summarize(rows, control=control)
        prior = [r["selected"]["key"] for r in completed(home)]
        blocked = [control, parent, *prior, *runtime.status(home)["blocked"]]
        chosen = select(dev, versions, blocked)
        candidate = chosen["key"]
        faults = cases(rows, control, candidate)
        freeze = dict(plan=digest(plan), fit=digest(fitted), training=training, dev_info=dev_info,
                      dev=digest(dev), blocked=blocked, selected=chosen, cases=faults)
        seal(folder/"freeze.json", freeze)
        # Alpha is spent once per frozen plan, before either independent allocation.
        attempt = store.spend(home, digest(freeze))
        clock = _time(home, folder, plan, candidate, deadline)
        blind, sizes = [], {}
        for batch in ("A", "B"):
            _announce(index, f'{chosen["name"]} / locked / confirmation {batch}')
            observed, sizes[batch] = league.matches(pool, home, folder/batch, allocate(batch),
                                                     batch, [control, candidate], opponents,
                                                     LIMITS, deadline)
            blind.extend(observed)
    league.check_stop(home, deadline)
    verdict = gate.judge(blind, candidate=candidate, control=control, opponents=opponents,
                         attempt=attempt, deals_per_batch=counts["batch"], timing=clock["stats"],
                         limits=LIMITS)
    confirm = gate.summarize(blind, control=control)
    report = dict(round=index, trigger=plan["trigger"]["reason"], start=plan["start"], end=time(),
                  control=control, parent=parent, recipe=plan["recipe"], selected=chosen,
                  external=[r["id"] for r in plan["external"]], fit=fitted, training=training,
                  freeze=digest(freeze), cases=faults, dev_info=dev_info, dev=dev, sizes=sizes,
                  confirm=confirm, timing=clock["stats"], clock=digest(clock), verdict=verdict)
    if protocol() != plan["protocol"] or digest(policies.engine_files()) != plan["protocol"]["engine"]:
        raise ValueError("protocol or engine changed during round")
    seal(folder/"report.json", report)
    return report


def _finish(home, folder, report):
    plan = read(folder/"plan.json")
    signal = plan["trigger"]
    if "id" in signal:
        runtime.ack(home, signal["id"])
    if plan["auto_stage"] and report["verdict"]["passed"]:
        from .verify import release
        release(home, folder)
    seal(folder/"done.json", dict(report=digest(report)))
    _announce(report["round"], "passed" if report["verdict"]["passed"] else "hold")


def run(home, *, n=1, jobs=4, counts=None, seconds=3600, auto_stage=False,
        online=False, reason="manual", thresholds=None, interval=0):
    """Serialize all entry points. A STOP file is honored at chunk boundaries."""
    home = Path(home).resolve()
    counts = COUNTS if counts is None else counts
    if (counts.keys() != COUNTS.keys() or any(type(v) is not int or v < 1 for v in counts.values())
            or counts["train"] < 64 or not 1 <= jobs <= 32 or not 1 <= n <= 100
            or not 0 < seconds <= 86400 or interval < 0):
        raise ValueError("invalid league budget")
    deadline = monotonic() + seconds
    results = []
    with store.coordinator(home):
        league.check_stop(home, deadline)
        radar.scan(home, online=online)
        hist = history.prepare(home)
        seal(home/"history.json", hist)
        policies.prepare()
        for _ in range(n):
            league.check_stop(home, deadline)
            folders = rounds(home)
            pending = folders and not (folders[-1]/"done.json").exists()
            if pending and (folders[-1]/"report.json").exists():
                report = read(folders[-1]/"report.json")
                _finish(home, folders[-1], report)
                results.append(report)
                continue
            reports = completed(home)
            if any(read(p/"done.json")["report"] != digest(r) for p,r in zip(folders,reports)):
                raise ValueError("completed report changed")
            folder = home / "rounds" / f"{len(reports)+1:06d}"
            signal = None
            if not pending:
                signal = runtime.trigger(home, **(thresholds or {}))
                if signal and signal["reason"] == "anomaly":
                    seal(home/"incidents"/(signal["id"]+".json"), signal)
                    runtime.ack(home, signal["id"])
                    break
                if reason == "scheduled" and not signal and reports and time()-reports[-1]["end"] < interval:
                    break
            plan = _plan(home, folder, reports, counts, jobs, signal or dict(reason=reason),
                         hist, auto_stage)
            report = execute(home, folder, plan, deadline)
            _finish(home, folder, report)
            results.append(report)
    return results
