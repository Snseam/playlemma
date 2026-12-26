"""V11 single-thread complete-call CPU/wall timing on shared public positions."""
from contextlib import contextmanager
from hashlib import sha256
import argparse
import json
from pathlib import Path
from threading import RLock

from pp45.arena import save
from v10 import measure as old
from .arena import _canonical, _factory, _sources

STRATA=old.STRATA
corpus=old.corpus
validate=old.validate
clear_caches=old.clear_caches
_LOCK=RLock()


def references():
    return {name:dict(model=name,mode="time") for name in ("V9","K8","K8fast")}


@contextmanager
def _adapter():
    """Reuse the V10 timer, restoring its module bindings after this call."""
    with _LOCK:
        previous=old._factory,old._sources
        old._factory,old._sources=_factory,_sources
        try:
            yield
        finally:
            old._factory,old._sources=previous


def budgets(report):
    """Compare nonforced mean CPU and wall against simultaneous V9 and K8fast."""
    configs=report["policies"]
    refs={}
    for model in ("V9","K8fast"):
        names=[k for k,c in configs.items() if c.get("model")==model and c.get("mode","time")=="time"]
        if len(names)==1:refs[model]=names[0]
    candidates=[k for k,c in configs.items() if c.get("model")=="V11"]
    out=dict(rule="Nonforced mean thread CPU and wall must each not exceed simultaneous V9 and K8fast.",
             p95_rule="Reported separately; does not alter the registered mean-time gate.",
             references=refs,candidates={})
    for name in candidates:
        checks={}
        for model,label in refs.items():
            own=report["summary"][name]["nonforced"]
            baseline=report["summary"][label]["nonforced"]
            clocks={}
            for clock in ("thread_cpu_ms","wall_ms"):
                a,b=own[clock],baseline[clock]
                clocks[clock]=dict(mean_ms=a["mean_ms"],reference_mean_ms=b["mean_ms"],
                                   mean_pass=a["mean_ms"]<=b["mean_ms"],
                                   p50_ms=a["p50_ms"],reference_p50_ms=b["p50_ms"],
                                   p95_ms=a["p95_ms"],reference_p95_ms=b["p95_ms"],
                                   p95_pass=a["p95_ms"]<=b["p95_ms"],
                                   over_20ms_rate=a["over_limit_rate"],
                                   reference_over_20ms_rate=b["over_limit_rate"])
            checks[model]=dict(clocks=clocks,mean_pass=all(v["mean_pass"] for v in clocks.values()),
                              p95_pass=all(v["p95_pass"] for v in clocks.values()))
        out["candidates"][name]=dict(references=checks,
            eligible=len(checks)==2 and all(c["mean_pass"] for c in checks.values()),
            p95_eligible=len(checks)==2 and all(c["p95_pass"] for c in checks.values()))
    if any(c.get("model")=="K8" for c in configs.values()) and "K8fast" in refs:
        normal=[k for k,c in configs.items() if c.get("model")=="K8" and c.get("mode","time")=="time"]
        if len(normal)==1:
            out["K8_vs_K8fast_action_disagreements"]=sum(
                r["results"][normal[0]]["action"]!=r["results"][refs["K8fast"]]["action"] for r in report["rows"])
    return out


def _warmup(out,data):
    """Keep warmup within the development seed block and disjoint from all test views."""
    path=out/"warmup.json"
    if path.exists():
        warm=validate(json.loads(path.read_text()))
    else:
        observed={r["seed"] for r in data["positions"]}
        for seed in (652700001,652400001,652100001):
            if not any(seed<=s<seed+150000 for s in observed):
                warm=corpus(seed,10,forced=10)
                break
        else:
            raise ValueError("Cannot find a disjoint development warmup block")
        save(path,warm)
    observed={r["seed"] for r in data["positions"]}
    if observed&{r["seed"] for r in warm["positions"]}:
        raise ValueError("Warmup overlaps measured deals")


def measure(policies,seed,per_stratum,out,*,corpus_path=None,timeout_ms=20.,order_seed=781003):
    """V10-compatible timer with V11 factory and independent development warmup.

    Corpus reuse is explicit via corpus_path. Existing timing.json is never
    overwritten. Sampling, posterior updates, feature encoding, model inference
    and continuation search inside choose(view) are all measured end to end.
    """
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"timing.json").exists():
        raise ValueError("Timing already exists; use a new directory")
    cp=out/"corpus.json"
    if corpus_path is not None:
        data=validate(json.loads(Path(corpus_path).read_text()))
    elif cp.exists():
        data=validate(json.loads(cp.read_text()))
    else:
        data=corpus(seed,per_stratum)
    if (data["seed"],data["per_stratum"])!=(seed,per_stratum):
        raise ValueError("Requested corpus parameters differ")
    if cp.exists() and json.loads(cp.read_text())!=data:
        raise ValueError("Frozen timing corpus changed")
    save(cp,data)
    _warmup(out,data)
    with _adapter():
        report=old.measure(policies,seed,per_stratum,out,corpus_path=cp,
                           timeout_ms=timeout_ms,order_seed=order_seed)
    report["budget"]=budgets(report)
    report["adapter_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    report["single_thread_scope"]="One calling thread, library thread environment set to one; CPU affinity is not imposed by macOS."
    save(out/"timing.json",report)
    return report


def calibrate(out,candidate,seed=652000001,per_stratum=30,*,reference_configs=None,corpus_path=None):
    policies=dict(V11=_canonical(candidate),**(references() if reference_configs is None else reference_configs))
    return measure(policies,seed,per_stratum,out,corpus_path=corpus_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--policies",required=True,help="JSON mapping of labels to policy configs")
    parser.add_argument("--seed",type=int,default=652000001)
    parser.add_argument("--per-stratum",type=int,default=30)
    parser.add_argument("--corpus-path",type=Path)
    args=parser.parse_args()
    report=measure(json.loads(args.policies),args.seed,args.per_stratum,args.out,corpus_path=args.corpus_path)
    print(json.dumps(dict(summary=report["summary"],budget=report["budget"]),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
