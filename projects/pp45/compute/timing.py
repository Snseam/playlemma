"""Freeze public positions, warm up separately, then time complete policy calls.

Examples
  python3 -B -m compute.timing freeze --split calibration --per-stratum 30
  python3 -B -m compute.timing measure --split calibration --tag initial
  python3 -B -m compute.timing measure --split holdout --tag candidate --policy K8=compute.timing:k8 --policy mine=my_module:choose

Native library caches persist as in real sequential play. Each measured view is
unique, warm-up views are disjoint, and shared Python caches are cleared before
each policy. Arbitrary callables can be supplied to measure() directly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import inspect
import json
from math import ceil
import os
from pathlib import Path
import platform
from random import Random
import statistics
import subprocess
import sys
import time

from pp45.engine import Move, deal
from pp45.player import View

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compute_data"
STARTS = {"calibration": 113000001, "holdout": 114000001, "warmup": 115000001}
STRATA = tuple((phase, action) for phase in ("early", "middle", "late")
               for action in ("lead", "reply"))
THREAD_ENV = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _name in THREAD_ENV:
    os.environ[_name] = "1"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def stratum(view):
    n = len(view.hand)
    return ("early" if n >= 9 else "middle" if n >= 4 else "late",
            "lead" if view.target is None else "reply")


def encode(view):
    return asdict(view)


def decode(row):
    def move(m):
        return Move(m["kind"], tuple(m["cards"]), m["rank"])
    return View(tuple(row["hand"]), row["opp_n"], row["seat"],
                move(row["target"]) if row["target"] is not None else None,
                tuple(row["bombs"]), tuple((p, move(m)) for p, m in row["history"]),
                tuple(move(m) for m in row["actions"]))


def corpus(split="calibration", per_stratum=30):
    if split not in STARTS or type(per_stratum) is not int or per_stratum <= 0:
        raise ValueError("Invalid corpus request")
    # Trajectories are independent random legal actions. At most one position
    # per deal is selected, so later measured positions cannot inherit a cached
    # observation from another decision in the same deal.
    selected = []
    counts = Counter()
    for seed in range(STARTS[split], STARTS[split] + 50000):
        s = deal(seed)
        rng = Random(seed + 73111)
        candidates = []
        while s.winner is None:
            v = View.from_state(s)
            k = stratum(v)
            if len(v.actions) > 1 and counts[k] < per_stratum:
                candidates.append((len(s.history), k, v))
            s = s.play(rng.choice(v.actions))
        if candidates:
            # Favor strata still short of quota, with no model outcomes used.
            shortest = min(counts[k] for _, k, _ in candidates)
            choices = [c for c in candidates if counts[c[1]] == shortest]
            ply, k, v = rng.choice(choices)
            selected.append(dict(seed=seed, ply=ply, stratum=list(k), view=encode(v)))
            counts[k] += 1
        if all(counts[k] == per_stratum for k in STRATA):
            break
    else:
        raise RuntimeError("Unable to fill all timing strata")
    return dict(split=split, start=STARTS[split], per_stratum=per_stratum,
                selection="random legal trajectories, at most one nonforced public view per deal, six strata balanced before policy timing",
                engine_sha256=digest(ROOT / "pp45/engine.py"),
                generator_sha256=digest(__file__), positions=selected)


def freeze(split, per_stratum):
    path = OUT / ("timing-corpus-" + split + ".json")
    if path.exists():
        data = json.loads(path.read_text())
        if data["per_stratum"] != per_stratum:
            raise ValueError("Corpus already frozen at a different size")
        validate(data)
    else:
        data = corpus(split, per_stratum)
        save(path, data)
    return path, data


def validate(data):
    if digest(ROOT / "pp45/engine.py") != data["engine_sha256"]:
        raise ValueError("Referee changed")
    seen = set()
    counts = Counter()
    for item in data["positions"]:
        if item["seed"] in seen:
            raise ValueError("Repeated deal")
        seen.add(item["seed"])
        v = decode(item["view"])
        s = deal(item["seed"])
        for p, m in v.history:
            if s.turn != p:
                raise ValueError("History turn differs")
            s = s.play(m)
        if View.from_state(s) != v or len(v.actions) <= 1 or len(v.history) != item["ply"]:
            raise ValueError("Invalid public timing view")
        k = stratum(v)
        if list(k) != item["stratum"]:
            raise ValueError("Wrong timing stratum")
        counts[k] += 1
    if counts != Counter({k: data["per_stratum"] for k in STRATA}):
        raise ValueError("Corpus strata differ")
    return data


def clear_shared_caches():
    # Both benchmark policies otherwise call the same memoized sample_hands.
    # Clearing these outside the timer charges each subsequent policy for its
    # own sampling, while never charging the cache maintenance itself.
    for mod, names in {
        "pp45.belief": ("sample_hands",),
        "pp45.engine": ("_generate",),
        "phase2.late": ("enumerate_worlds",),
        "pp45.forecast": ("_continue", "_rollout"),
        "challenge.student": ("convert",),
        "challenge.match": ("convert",),
    }.items():
        module = sys.modules.get(mod)
        if module is not None:
            for name in names:
                fn = getattr(module, name, None)
                if hasattr(fn, "cache_clear"):
                    fn.cache_clear()


def k8(view):
    from challenge.match import pick
    return pick(view, "K8")[0]


@lru_cache(maxsize=1)
def _student():
    from challenge.student import Student, OUT
    return Student(OUT / "v6-4.bin")


def v6_equal8(view):
    return _student().choose(view, worlds=8, top=5, bonus=3., prior=3.)


def v6_16x5(view):
    return _student().choose(view, worlds=16, top=5, bonus=3., prior=3.)


def v6_24x5(view):
    return _student().choose(view, worlds=24, top=5, bonus=3., prior=3.)


@lru_cache(maxsize=1)
def _agent():
    from challenge.agent import Agent
    from challenge.student import OUT
    return Agent(OUT / "v6-4.bin")


def v7_equal8(view):
    return _agent().choose(view, worlds=8, top=5, bonus=3., prior=3.)


def resolve(text):
    module, attr = text.split(":", 1)
    fn = getattr(import_module(module), attr)
    if not callable(fn):
        raise TypeError(text + " is not callable")
    return fn


def quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("Invalid percentile")
    values = sorted(values)
    return values[max(0, ceil(q * len(values)) - 1)]


def metric(values, timeout_ms):
    return dict(n=len(values), mean_ms=statistics.fmean(values),
                p50_ms=quantile(values, .5), p95_ms=quantile(values, .95),
                p99_ms=quantile(values, .99), maximum_ms=max(values),
                over_limit=sum(x > timeout_ms for x in values),
                over_limit_rate=sum(x > timeout_ms for x in values) / len(values))


def call(fn, view):
    clear_shared_caches()
    cpu = time.thread_time_ns()
    process = time.process_time_ns()
    wall = time.perf_counter_ns()
    answer = fn(view)
    elapsed = time.perf_counter_ns() - wall
    total = time.process_time_ns() - process
    used = time.thread_time_ns() - cpu
    if type(answer) is not int or not 0 <= answer < len(view.actions):
        raise ValueError("Timed policy returned an illegal action index")
    return dict(action=answer, thread_cpu_ms=used / 1e6,
                process_cpu_ms=total / 1e6, wall_ms=elapsed / 1e6)


def environment():
    files = list((ROOT / "challenge/cache").glob("*.so"))
    files += [ROOT / "challenge_data/v6-4.bin", ROOT / "challenge/cache/model.js"]
    try:
        compiler = subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        compiler = None
    return dict(python=sys.version, executable=sys.executable, compiler=compiler,
                platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                thread_environment={k: os.environ.get(k) for k in THREAD_ENV},
                binary_sha256={str(p.relative_to(ROOT)): digest(p) for p in files if p.exists()},
                clocks={k: vars(time.get_clock_info(k)) for k in
                        ("thread_time", "process_time", "perf_counter")})


def policy_sources(policies):
    out = {}
    for name, fn in policies.items():
        path = inspect.getsourcefile(fn)
        if path and Path(path).is_file():
            out[name] = dict(path=str(Path(path).resolve()), sha256=digest(path))
        else:
            out[name] = None
    return out


def measure(data, policies, warmup, *, order_seed=781003, timeout_ms=20., source_names=None):
    """Time callable(view)->int policies in one process and one calling thread.

    timeout_ms reports overruns after completion. It does not interrupt calls.
    Supplied views already include the referee's legal action list. Timed calls
    include all policy sampling, inference, posterior and ending solver work.
    """
    validate(data)
    validate(warmup)
    if not policies or len(policies) != len(set(policies)) or timeout_ms <= 0:
        raise ValueError("Invalid timing request")
    measured_seeds = {r["seed"] for r in data["positions"]}
    if measured_seeds & {r["seed"] for r in warmup["positions"]}:
        raise ValueError("Warmup and measured deals overlap")
    sources = policy_sources(policies)
    names = list(policies)
    # Policy loading and first-use compilation/loading are included here only.
    for item in warmup["positions"]:
        view = decode(item["view"])
        for name in names:
            call(policies[name], view)
    rows = []
    rng = Random(order_seed)
    indices = list(range(len(data["positions"])))
    rng.shuffle(indices)
    for ordinal, index in enumerate(indices):
        item = data["positions"][index]
        view = decode(item["view"])
        # Cyclic rotation with a fixed initial shuffle balances first position.
        if ordinal % len(names) == 0:
            rng.shuffle(names)
        order = names[ordinal % len(names):] + names[:ordinal % len(names)]
        results = {}
        for name in order:
            results[name] = call(policies[name], view)
        rows.append(dict(index=index, seed=item["seed"], ply=item["ply"],
                         stratum=item["stratum"], opponents=view.opp_n,
                         legal_actions=len(view.actions), order=list(order), results=results))
    summary = {}
    for name in policies:
        def summarize(rr):
            return {k: metric([r["results"][name][k] for r in rr], timeout_ms)
                    for k in ("thread_cpu_ms", "process_cpu_ms", "wall_ms")}
        summary[name] = dict(overall=summarize(rows), strata={
            "/".join(k): summarize([r for r in rows if r["stratum"] == list(k)])
            for k in STRATA})
    if policy_sources(policies) != sources:
        raise ValueError("A timed policy source changed during measurement")
    return dict(split=data["split"], timeout_ms=timeout_ms,
                overrun_definition="Completed call exceeds threshold; no abort or fallback is applied",
                order_seed=order_seed, policies=source_names or {
                    k: getattr(v, "__module__", "") + ":" + getattr(v, "__qualname__", repr(v))
                    for k, v in policies.items()},
                policy_sources=sources,
                measured_positions=len(rows), warmup_positions=len(warmup["positions"]),
                environment=environment(),
                cache_policy="disjoint warmup and one unique public view per measured deal; clear shared Python sampling, engine, conversion and ending enumeration caches before each call; retain native cross-decision caches with their normal eviction limits",
                referee_view_construction_timed=False, model_loading_timed=False,
                timing_source_sha256=digest(__file__), summary=summary, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="operation", required=True)
    freeze_ap = sub.add_parser("freeze")
    freeze_ap.add_argument("--split", choices=STARTS, default="calibration")
    freeze_ap.add_argument("--per-stratum", type=int, default=30)
    run_ap = sub.add_parser("measure")
    run_ap.add_argument("--split", choices=("calibration", "holdout"), default="calibration")
    run_ap.add_argument("--tag", required=True)
    run_ap.add_argument("--policy", action="append", help="label=module:function")
    run_ap.add_argument("--timeout-ms", type=float, default=20.)
    run_ap.add_argument("--order-seed", type=int, default=781003)
    a = ap.parse_args()
    if a.operation == "freeze":
        path, data = freeze(a.split, a.per_stratum)
        print(path, len(data["positions"]), digest(path))
        return
    if not a.tag.replace("-", "").replace("_", "").isalnum():
        ap.error("Tag must contain letters, digits, dash or underscore")
    path = OUT / ("timing-" + a.tag + ".json")
    if path.exists():
        ap.error("Use a new timing tag to preserve existing evidence")
    source_names = dict(p.split("=", 1) for p in (a.policy or [
        "K8=compute.timing:k8", "V6-8x5=compute.timing:v6_equal8"]))
    if len(source_names) != len(a.policy or source_names):
        ap.error("Policy labels must be unique")
    source = OUT / ("timing-corpus-" + a.split + ".json")
    warm = OUT / "timing-corpus-warmup.json"
    data = json.loads(source.read_text())
    warmup = json.loads(warm.read_text())
    policies = {name: resolve(text) for name, text in source_names.items()}
    plan_path = OUT / ("timing-" + a.tag + "-plan.json")
    plan = dict(corpus=str(source.relative_to(ROOT)), corpus_sha256=digest(source),
                warmup=str(warm.relative_to(ROOT)), warmup_sha256=digest(warm),
                policies=source_names, timeout_ms=a.timeout_ms, order_seed=a.order_seed,
                timer_sha256=digest(__file__), policy_sources=policy_sources(policies),
                environment=environment())
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        ap.error("Frozen timing definition differs")
    save(plan_path, plan)
    report = measure(data, policies, warmup, order_seed=a.order_seed,
                     timeout_ms=a.timeout_ms, source_names=source_names)
    report["plan_sha256"] = digest(plan_path)
    save(path, report)
    for name, result in report["summary"].items():
        print(name, json.dumps(result["overall"]))
    print(path)


if __name__ == "__main__":
    main()
