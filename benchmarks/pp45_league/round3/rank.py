"""Matched counterfactual comparison on reachable deep continuations."""
import argparse
import ctypes as C
import json
from random import Random
from time import monotonic, process_time, perf_counter_ns, thread_time_ns
from scan import window, fingerprint, HERE, check, end_at, read, deal, next_view, digest, deep
from gpu.sample_fast import sample_hands
from research.pp45_league.conditional import Conditional, BUDGET, REF, PHASE
from run import ROOT, np


def events(name):
    path = HERE/name/"openings.jsonl"
    report = read(path.parent/"reach.json")
    if report["sha"] != digest(path) or report["input_sha"] != digest(HERE/"preflight.json"):
        raise ValueError("Changed scan")
    if fingerprint(window(name)) != read(HERE/"preflight.json")["hashes"][name]:
        raise ValueError("Changed deals")
    for s, line in zip(window(name), path.read_text().splitlines(), strict=True):
        r = json.loads(line)
        if r["seed"] != s:
            raise ValueError("Seed mismatch")
        v = next_view(deal(s), r["lead"])
        if len(r["ids"]) >= 2:
            if v is None:
                raise ValueError("Cannot pass")
            yield r, v


def gap_error(values, target):
    d = np.asarray(values)-target
    i, j = np.triu_indices(len(d),1)
    return float(np.mean((d[i]-d[j])**2))


def outcome(r, v, actor, order):
    row = dict(seed=r["seed"], lead=r["lead"], ids=r["ids"], family=v.history[0][1].kind,
               order=order, timings={})
    blank = (C.c_float*len(actor.params))()
    for name in order+["reference"]:
        sample_hands.cache_clear()
        for buf in (blank,actor.params):
            if not actor.roller.lib.fast11_init(buf, len(buf)):
                raise ValueError("Rollout reset")
        a,b = thread_time_ns(), perf_counter_ns()
        result = deep.choose(v) if name == "deep" else actor.evaluate(v,name)
        row["timings"][name] = [thread_time_ns()-a,perf_counter_ns()-b]
        row[name] = result
        if name != "deep" and result["ids"] != r["ids"]:
            raise ValueError("Different candidates")
    if row["iid"]["action"] != row["deep"] or row["iid"]["rollouts"] != row["strat"]["rollouts"]:
        raise ValueError("Changed baseline or compute count")
    return row


def paired_stat(x):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(270327)
    values = np.concatenate([x[rng.integers(0,len(x),(500,len(x)))].mean(1) for _ in range(40)])
    return dict(mean=float(x.mean()), ci95=np.quantile(values,[.025,.975]).tolist())


def summary(rows):
    if not rows:
        return dict(views=0)
    ref = [np.array(r["reference"]["values"]) for r in rows]
    metrics = {}
    for name in ("iid","strat"):
        metrics[name] = dict(
            mse=[gap_error(r[name]["values"],x) for r,x in zip(rows,ref)],
            missed=[int(r[name]["action"] != r["reference"]["action"]) for r in rows],
            regret=[float(max(x)-x[r["ids"].index(r[name]["action"])]) for r,x in zip(rows,ref)])
    result = dict(views=len(rows),
                  candidates=sum(len(r["ids"]) for r in rows),
                  changed=sum(r["strat"]["action"] != r["deep"] for r in rows),
                  counts={k:sum(r[k]["rollouts"] for r in rows) for k in ("iid","strat","reference")})
    for key in ("mse","missed","regret"):
        a,b = [np.asarray(metrics[k][key]) for k in ("iid","strat")]
        result[key] = dict(iid=float(a.mean()), strat=float(b.mean()), delta=paired_stat(b-a))
    times = {m:np.array([r["timings"][m] for r in rows])/1e6 for m in ("deep","iid","strat","reference")}
    result["timing"] = {m:dict(cpu=float(t[:,0].mean()),wall=float(t[:,1].mean()),
                  wall_p95=float(np.quantile(t[:,1],.95))) for m,t in times.items()}
    result["timing_delta"] = {m:{k:paired_stat((times["strat"]-times[m])[:,i])
                                for i,k in enumerate(("cpu","wall"))} for m in ("deep","iid")}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["pilot","a","b"])
    args = parser.parse_args()
    end = end_at(320)
    folder = HERE/args.name
    rng = Random(270325)
    t,c = monotonic(),process_time()
    actor = Conditional()
    path = folder/"ranking.jsonl"
    cases = list(events(args.name))
    if cases:
        actor.evaluate(cases[0][1],"strat")
        deep.choose(cases[0][1])
    with path.open("x") as f:
        for r,v in cases:
            check(end)
            order = ["deep","iid","strat"]
            rng.shuffle(order)
            print(json.dumps(outcome(r,v,actor,order), separators=(",",":")), file=f, flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    report = summary(rows)
    o = dict(phase=PHASE, budget=BUDGET, reference=REF, summary=report,
             sha256=digest(path), wall_s=monotonic()-t, cpu_s=process_time()-c,
             policy_sha=digest(ROOT/"research/pp45_league/conditional.py"))
    with (folder/"rank.json").open("x") as f:
        print(json.dumps(o,indent=2),file=f)
    print(args.name,o["wall_s"],report,flush=True)


if __name__ == "__main__":
    main()
