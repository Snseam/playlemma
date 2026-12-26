"""V8 fixed budget confirmatory protocol. Use --run only for a fresh series."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from pp45.arena import save
from challenge.arena import freeze
from challenge.stats import stats
from .generate import CACHE,OUT,ROOT
from .arena import run,spec,verify
from .policy import decide

PRIMARY=dict(worlds=24,top=3,paired=False,prior=4.,bonus=2.)
STRICT=dict(worlds=8,top=5,paired=False,prior=4.,bonus=2.)
BATCHES={
    "cpu-A":spec(121410001,4500,**PRIMARY),
    "cpu-B":spec(122730001,4500,**PRIMARY),
    "strict8":spec(123890001,3000,**STRICT),
    "raw":spec(124320001,1500,enemy="pure",worlds=0),
    "runfast":spec(125590001,1000,enemy="RF",**PRIMARY),
    "v2max":spec(126800001,1000,enemy="V2",**PRIMARY),
}
FILES=["compact/final.py","compact/train.py","compute/timing.py","compact/pilot.py",
       "compact_data/train.json","compact_data/generate.json","compact_data/d824/summary.json",
       "compute_data/timing-pilot-24.json","compute_data/timing-corpus-holdout.json",
       "compute_data/timing-corpus-warmup.json","compute_data/timing-corpus-calibration.json"]
BINS=["compact/cache/player.so","challenge/cache/sim.so","challenge/cache/model.js",
      "runfast/cache/weights.bin","runfast/cache/infer.so"]


def choose(view):return decide(view,**PRIMARY)
def strict(view):return decide(view,**STRICT)
def digest(p):return sha256((ROOT.parent/p).read_bytes()).hexdigest()


def protocol():
    return dict(version="V8",batches=BATCHES,primary=["cpu-A","cpu-B"],
        selected_by="Fixed 300 nonforced calibration views and development 117000001..117001500 only",
        criteria="Require both primary 4500-deal paired 95% bootstrap intervals separately above .50 win / 0 net, plus mean thread CPU and wall time per decision no greater than K8 on 600 separate nonforced views.",
        secondary="strict8 shares the exact PP sampler, finish rule and top-five cap with K8. Both enumerate singleton opponents. raw uses neither search nor auto finish.",
        timing="Single calling thread, no deadline fallback. 20ms overruns reported. Threshold does not truncate search.",
        flags="Apple clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC",
        source_sha256={p:digest(p) for p in FILES})


def lock(native=False):
    path=OUT/"confirmation-plan.json"
    if not path.exists():
        if not native or any((OUT/k/"games.jsonl").exists() for k in BATCHES):raise ValueError("Prior games")
        save(path,dict(**protocol(),binary_sha256={p:digest(p) for p in BINS}))
    stored=json.loads(path.read_text())
    binaries=stored.pop("binary_sha256")
    if stored!=protocol():raise ValueError("Protocol changed")
    if native and any(digest(k)!=v for k,v in binaries.items()):raise ValueError("Changed native input")
    used=set()
    for name,cfg in BATCHES.items():
        for k,v in cfg["sha256"].items():
            if digest(k)!=v:raise ValueError(k)
        seeds=set(range(cfg["seed"],cfg["seed"]+cfg["n"]))
        if used&seeds:raise ValueError("cross-batch overlap")
        used.update(seeds)
        freeze(OUT/name,cfg)
    print("plan",sha256(path.read_bytes()).hexdigest(),flush=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--freeze",action="store_true")
    ap.add_argument("--rerun",type=int,default=0)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    lock(a.run or a.freeze)
    if a.freeze:return
    log={}
    for name,cfg in BATCHES.items():
        log[name]=run(name,cfg,a.workers) if a.run else verify(name,a.rerun)
    pairs=[json.loads(line) for name in ("cpu-A","cpu-B") for line in (OUT/name/"games.jsonl").read_text().splitlines()]
    combined=stats(pairs)
    timing=json.loads((ROOT.parent/"compute_data"/"timing-v8-final.json").read_text())
    if timing["measured_positions"]!=600 or timing["split"]!="holdout":raise ValueError("timing set")
    t=timing["summary"]
    ratios={field:t["V8"]["overall"][field]["mean_ms"]/t["K8"]["overall"][field]["mean_ms"]
            for field in ("thread_cpu_ms","wall_ms")}
    approved=all(log[k]["passed"] for k in ("cpu-A","cpu-B")) and max(ratios.values())<=1.
    summary=dict(primary=combined,ratios=ratios,passed=approved,
           timing_sha256=digest("compute_data/timing-v8-final.json"),
           journals={k:digest("compact_data/"+k+"/games.jsonl") for k in BATCHES})
    if a.run:save(OUT/"confirmation.json",summary)
    if json.loads((OUT/"confirmation.json").read_text())!=summary:raise ValueError("Summary mismatch")
    print(approved,combined["win_rate"],combined["net"],ratios)


if __name__=="__main__":main()
