"""Frozen V7 tests. Always write every batch definition before the first game."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pp45.arena import save
from .study import run, spec, verify
from .arena import freeze
from .student import OUT, ROOT

BATCHES={
    "A":spec(91310001,3000),
    "B":spec(93610001,3000),
    "stress48":spec(95010001,1500,"K48"),
    "v2max":spec(96000001,1000,"V2"),
    "equal8":spec(97000001,1500,"K8",worlds=8,top=5),
}
PROTOCOL=dict(candidate="V7",primary=["A","B"],batches=BATCHES,
    secondary=["stress48","v2max","equal8","live-v2"],
    live=dict(seed=98000001,deals=128,model="sol/v2/low",batch=16),
    previous="8000001..8000900 for development, 8103001..8121000 for policy improvement",
    decision="Both fixed 3000-deal primary batches separately require BOTH paired bootstrap 95% lower endpoints: win > .50 and net > 0. No early stopping or model selection on these deals.",
    sampling="20000 percentile bootstrap draws by whole shuffled deal. Same cards and physical first seat in both legs.",
    budget="At most 128 shared worlds and 8 candidates for V7. Equal8 ablates to 8 and 5. K8 and K48 use 8 and 48 draws, respectively, top 5.",
    runner_sha256=sha256((ROOT/"confirm.py").read_bytes()).hexdigest())


def lock():
    plan=OUT/"confirmation-plan.json"
    if not plan.exists():
        if any((OUT/k/"games.jsonl").exists() for k in BATCHES):
            raise RuntimeError("Unexpected games before freeze")
        save(plan,PROTOCOL)
    if json.loads(plan.read_text())!=PROTOCOL:raise RuntimeError("Protocol changed")
    seen=set()
    for k,cfg in BATCHES.items():
        r=set(range(cfg["seed"],cfg["seed"]+cfg["n"]))
        if seen&r:raise RuntimeError("seed collision")
        seen.update(r)
        freeze(OUT/k,cfg)
    print("protocol",sha256(plan.read_bytes()).hexdigest(),flush=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--batch",choices=list(BATCHES))
    ap.add_argument("--rerun",type=int,default=0)
    a=ap.parse_args()
    lock()
    done={}
    for k,cfg in BATCHES.items():
        if a.batch and a.batch!=k:continue
        r=run(k,cfg,a.workers) if a.run else verify(k,a.rerun)
        done[k]=r["passed"]
    if not a.batch:print("Both primary criteria passed",all(done[k] for k in PROTOCOL["primary"]))


if __name__=="__main__":
    main()
