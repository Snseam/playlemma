"""V9 disjoint confirmation. Bind all inputs before timing or playing."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pp45.arena import save
from challenge.arena import freeze
from challenge.stats import stats
from compute import timing
from .generate import ROOT,OUT
from .contest import run,spec,verify
from .quick import decide

PRIMARY=dict(worlds=34,top=3,prior=6.,bonus=1.,cut=.21,extra=True)
STRICT=dict(worlds=8,top=5,prior=6.,bonus=1.,cut=0.,extra=False)
BATCHES={
    "v9-A":spec(131173001,14000,**PRIMARY),
    "v9-B":spec(132497001,14000,**PRIMARY),
    "v9-strict":spec(133633001,4000,**STRICT),
    "v9-pure":spec(134879001,2000,enemy="pure",worlds=0,extra=False),
    "v9-runfast":spec(135923001,1500,enemy="RF",**PRIMARY),
    "v9-v2max":spec(136174001,1500,enemy="V2",**PRIMARY),
    "v9-k48":spec(137202001,1200,enemy="K48",**PRIMARY),
}
MAIN=("v9-A","v9-B")
FILES=["compact/lock9.py","compact/train.py","compact/small.py","compact/light.py",
       "compact/speed.py","compact/cal9b.py","compact/preflight.py","compute/timing.py",
       "compact_data/preflight9.json","compact_data/small.json","compact_data/train.json",
       "compact_data/generate.json","compact_data/d9t/summary.json","compact_data/d9t/plan.json",
       "compute_data/timing-quick-t.json","compute_data/timing-corpus-holdout9.json",
       "compute_data/timing-corpus-warmup.json","compute_data/timing-corpus-calibration.json",
       "compact_data/confirmation-plan.json","runfast_data/checkpoint.json"]
BINS=["compact/cache/player.so","compact/cache/quick.so","compact/cache/sim-fma.so",
      "challenge/cache/sim.so","challenge/cache/model.js","runfast/cache/weights.bin","runfast/cache/infer.so"]
CLOCK="compute_data/timing-v9-final.json"
LOCK=OUT/"confirmation9-plan.json"


def digest(p):return sha256((ROOT.parent/p).read_bytes()).hexdigest()
def choose(v):return decide(v,**PRIMARY)
def strict(v):return decide(v,**STRICT)
def only_net(v):return decide(v,worlds=0,extra=False)


def protocol():
    return dict(version="V9",batches=BATCHES,primary=list(MAIN),primary_k8="unchanged challenge.match.pick",
        development="127100001..127103600, 129040001..129045200, calibration 113000001 forward. Prior V8 did not pass.",
        criteria="Both primary 14000-deal paired batches must independently exceed .50 win and 0 net at their respective 95% bootstrap lower bounds. No optional stopping. Additionally both mean thread CPU and mean wall time at most each of original K8 and accelerated K8 on 1200 fresh stratified views. Require K8 and K8fast to agree on all 1200 decisions.",
        secondary="8 by 5 identical cap and sampler, enumerate singleton worlds, identical immediate finish, no posterior, no end solver, no extra bomb test. Pure is direct argmax on each full legal list. Other opponents use primary V9.",
        timing=dict(split="holdout9",start=128330001,count=1200,warm=60,order_seed=781003,timeout=20.,
                    policy="Single thread. Overruns recorded, no deadline fallback. No other matches running."),
        flags="clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC. Explicit single-rounding FMA for both optimized paths.",
        source_sha256={p:digest(p) for p in FILES})


def lock(native=False):
    if not LOCK.exists():
        if not native or (ROOT.parent/CLOCK).exists() or any((OUT/k/"games.jsonl").exists() for k in BATCHES):
            raise ValueError("Already seen")
        save(LOCK,dict(**protocol(),binary_sha256={p:digest(p) for p in BINS}))
    stored=json.loads(LOCK.read_text())
    binaries=stored.pop("binary_sha256")
    if stored!=protocol():raise ValueError("Protocol changed")
    if native and any(digest(k)!=v for k,v in binaries.items()):raise ValueError("Changed binary")
    ranges=[]
    for path in (ROOT.parent/"compact_data", ROOT.parent/"challenge_data", ROOT.parent/"runfast_data"):
        for p in path.glob("*/plan.json"):
            if path==OUT and p.parent.name in BATCHES:continue
            d=json.loads(p.read_text())
            if "seed" in d and "n" in d:ranges.append(range(d['seed'],d['seed']+d["n"]))
    for name,cfg in BATCHES.items():
        for k,v in cfg["sha256"].items():
            if digest(k)!=v:raise ValueError(k)
        seeds=range(cfg["seed"],cfg["seed"]+cfg["n"])
        if any(s.start<seeds.stop and seeds.start<s.stop for s in ranges):raise ValueError("Overlapping seeds")
        ranges.append(seeds)
        freeze(OUT/name,cfg)
    print("plan",sha256(LOCK.read_bytes()).hexdigest(),flush=True)


def time_trial():
    from .speed import optimized
    if (ROOT.parent/CLOCK).exists():raise ValueError("Holdout already measured")
    timing.STARTS["holdout9"]=128330001
    _,data=timing.freeze("holdout9",200)
    _,warm=timing.freeze("warmup",10)
    if data!=json.loads(json.dumps(timing.corpus("holdout9",200))):raise ValueError("Corpus changed")
    report=timing.measure(data,{"K8":timing.k8,"K8fast":optimized,"V9":choose},warm)
    report['frozen_sha256']=sha256(LOCK.read_bytes()).hexdigest()
    save(ROOT.parent/CLOCK,report)


def limits():
    data=json.loads((ROOT.parent/CLOCK).read_text())
    if data["measured_positions"]!=1200 or data["split"]!="holdout9" or data["frozen_sha256"]!=sha256(LOCK.read_bytes()).hexdigest():
        raise ValueError("Timing trial not bound to this plan")
    if len(data["rows"])!=1200 or len(set(row["seed"] for row in data['rows']))!=1200:raise ValueError("Missing timing data")
    t=data["summary"]
    ratios={}
    for ref in ("K8","K8fast"):
        ratios[ref]={field:t["V9"]["overall"][field]["mean_ms"]/t[ref]["overall"][field]["mean_ms"]
                    for field in ("thread_cpu_ms","wall_ms")}
    mismatch=sum(r["results"]["K8"]["action"]!=r["results"]["K8fast"]["action"] for r in data["rows"])
    print("ratios",ratios,"reference disagreements",mismatch,flush=True)
    return ratios,mismatch


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--time",action="store_true")
    ap.add_argument("--rerun",type=int,default=0)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    lock(a.run or a.freeze or a.time)
    if a.freeze:return
    if a.time:time_trial()
    ratios,mismatch=limits()
    if a.time and not a.run:return
    log={}
    for name,cfg in BATCHES.items():
        log[name]=run(name,cfg,a.workers) if a.run else verify(name,a.rerun)
    pairs=[json.loads(l) for name in MAIN for l in (OUT/name/"games.jsonl").read_text().splitlines()]
    combined=stats(pairs)
    budget=not mismatch and all(max(x.values())<=1. for x in ratios.values())
    summary=dict(primary=combined,ratios=ratios,matched=budget,passed=budget and all(log[k]["passed"] for k in MAIN),
        timing_sha256=digest(CLOCK),journals={k:digest("compact_data/"+k+"/games.jsonl") for k in BATCHES})
    if a.run:save(OUT/"confirmation9.json",summary)
    if json.loads((OUT/"confirmation9.json").read_text())!=summary:raise ValueError("Summary mismatch")
    print(summary["passed"],combined["win_rate"],combined["net"],ratios)


if __name__=="__main__":main()
