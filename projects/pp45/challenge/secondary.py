"""Secondary stress replication and paired ablations. No change to primary tests."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from .study import spec,run,verify
from .confirm import BATCHES
from .arena import freeze
from .stats import compare
from .student import OUT,ROOT
from pp45.arena import save

CASES={
    "stress48b":spec(99040001,1500,"K48"),
    "eight-flat":spec(97000001,1500,worlds=8,top=5,power=0),
    "full-128":spec(97000001,1500),
    "flat-128":spec(97000001,1500,power=0),
    "five-128":spec(97000001,1500,top=5),
}
CONTRASTS=[("full-128","flat-128"),("full-128","five-128"),
           ("five-128","equal8"),("equal8","eight-flat"),("full-128","equal8")]
PLAN=dict(role="secondary experiments after K8 A+B and the first stress test, no candidate selection",
          version="V7 unchanged",cases=CASES,equal8=BATCHES["equal8"],contrasts=CONTRASTS,
          runner_sha256=sha256((ROOT/"secondary.py").read_bytes()).hexdigest())


def read(name):
    return [json.loads(line) for line in (OUT/name/"games.jsonl").read_text().splitlines()]


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--rerun",type=int,default=0)
    a=ap.parse_args()
    path=OUT/"secondary-plan.json"
    if not path.exists():
        if any((OUT/name/"games.jsonl").exists() for name in CASES):raise ValueError("existing trial")
        save(path,PLAN)
    if json.loads(path.read_text())!=json.loads(json.dumps(PLAN)):raise ValueError("Changed plan")
    for name,cfg in CASES.items():freeze(OUT/name,cfg)
    print("secondary protocol",sha256(path.read_bytes()).hexdigest(),flush=True)
    for name,cfg in CASES.items():
        if a.run:run(name,cfg,a.workers)
        else:verify(name,a.rerun)
    verify("equal8",a.rerun)
    differences={f"{x} vs {y}":compare(read(x),read(y)) for x,y in CONTRASTS}
    path=OUT/"contrasts.json"
    if a.run:save(path,differences)
    if differences!=json.loads(path.read_text()):raise ValueError("Difference changed")
    print(differences)


if __name__=="__main__":main()
