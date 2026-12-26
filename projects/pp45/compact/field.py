"""Supplementary timing on real nonforced decisions, no model selection."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from compute import timing as t
from pp45.engine import deal
from pp45.player import View
from .generate import OUT,ROOT
from .lock9 import choose,strict,only_net,LOCK
from .speed import optimized
from .contest import rival

def cpu_reference(v):return rival(v,"pure")

def sample():
    # From every 20th deal, choose one of the decisions in its two legs uniformly.
    # Hybrid sampling weights deals equally, not games with longer trajectories.
    rows=[]
    for name in ["v9-A","v9-B"]:
        lines=(OUT/name/"games.jsonl").read_text().splitlines()
        if len(lines)!=14000:raise ValueError("Incomplete primary batch")
        for line in lines[::20]:
            options=[]
            for g in json.loads(line):
                s=deal(g["seed"])
                for j,a in enumerate(g["steps"]):
                    v=View.from_state(s)
                    if len(v.actions)>1:
                        options.append((g["seed"],j,v,"V9" if v.seat==g["seat"] else "K8",a))
                    s=s.play(v.actions[a])
            if not options:continue
            seed,j,v,actor,a=Random(g['seed']+8282).choice(options)
            rows.append(dict(seed=seed,ply=j,view=v,actor=actor,chosen=a))
    if len({r["seed"] for r in rows})!=len(rows):raise ValueError("overlapping positions")
    return rows


def measure(kind):
    path=ROOT.parent/"compute_data"/("timing-reached-"+kind+".json")
    if path.exists():raise ValueError("Select an unused output file")
    policy={"primary":{"K8":t.k8,"K8fast":optimized,"V9":choose},
            "strict":{"K8":t.k8,"K8fast":optimized,"V9-strict":strict},
            "pure":{"K-pure":cpu_reference,"V9-pure":only_net}}[kind]
    rows=sample()
    _,warm=t.freeze('warmup',10)
    for item in warm['positions']:
        v=t.decode(item['view'])
        for fn in policy.values():t.call(fn,v)
    rng=Random(736521);rng.shuffle(rows)
    names=list(policy);out=[]
    for k,item in enumerate(rows):
        if k%len(names)==0:rng.shuffle(names)
        n=k%len(names);order=names[n:]+names[:n]
        view=item.pop('view')
        r={key:t.call(policy[key],view) for key in order}
        if kind=='primary' and r[item["actor"]]["action"]!=item['chosen']:raise ValueError("Replay mismatch")
        out.append(dict(**item,order=order,stratum=t.stratum(view),results=r))
    summary={name:{k:t.metric([r['results'][name][k] for r in out],20.) for k in ('thread_cpu_ms','wall_ms','process_cpu_ms')} for name in names}
    result=dict(plan_sha256=sha256(LOCK.read_bytes()).hexdigest(),code_sha256=t.digest(__file__),
        description="Post-hoc timing. Every twentieth primary deal, one uniformly drawn nonforced decision across both games if any. No tuning.",
        kind=kind,n=len(out),actor_counts=dict(Counter(r['actor'] for r in out)),warmup=60,
        reference_disagreements=None if kind=='pure' else sum(r['results']['K8']['action']!=r['results']['K8fast']['action'] for r in out),
        summary=summary,rows=out,environment=t.environment())
    t.save(path,result)
    print(kind,len(out),result["reference_disagreements"],{n:[round(v[f]["mean_ms"],5) for f in ("thread_cpu_ms","wall_ms")] for n,v in summary.items()})

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind",choices=["primary","strict","pure"])
    measure(ap.parse_args().kind)
