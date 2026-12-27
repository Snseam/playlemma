"""Verify every leg, same-view certificate and control/candidate difference in the V8.3 holdout."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import expm1, log
import os
from pathlib import Path
import signal
from time import time

from benchmarks.doudizhu import paired, v7_audit, v7_lock, v7_verify
from benchmarks.doudizhu.v8 import base_match
from benchmarks.doudizhu.v8.v83 import trial


def outcomes(g,side):
    if g["landlord"] is None:
        return .5, 0
    score = (1-2*side)*g["scores"][g["landlord"]]
    return int(score>0),score


def zero_event_bound(n):
    """One-sided 95% binomial upper limit when zero deals contain a flip."""
    return -expm1(log(.05)/n)


def evaluate(mode,raw,obs,root=None):
    start,count=trial.SCHEDULE[mode]
    records=list(map(json.loads,raw.splitlines()))
    monitoring=list(map(json.loads,obs.splitlines()))
    if len(records)!=count or any(s["ci"] or s["load"]>24 or s["rss_peak_mib"]>1000 for s in monitoring):
        raise ValueError("incomplete series or inconsistent host logs")
    if len(monitoring) < (count+15)//16+1:
        raise ValueError("missing host observations")
    groups=[[],[]]
    net_delta, wp_delta, events = [], [], []
    stats=Counter(games=2*count,triggered=0,changed=0,won_back=0,lost=0,gain=0,cost=0,
                  checked_legs=0,checked_actions=0,full_reruns=0,rerun_actions=0)
    for seed,row in zip(range(start,start+count),records,strict=True):
        if root and seed%32==0:
            trial.permit(root)
            trial.monitor()
        if (row["seed"]!=seed or row["mode"]!=mode or len(row["control"])!=2 or
                row["control"][0]["bids"]!=row["control"][1]["bids"]):
            raise ValueError("unpaired or out-of-order deal")
        current=[]
        dw=dn=0
        for side,old,event,new in zip(range(2),row["control"],row["events"],row["reruns"],strict=True):
            base_match.leg(seed,side,mode,old)
            stats["checked_legs"]+=1
            stats["checked_actions"]+=len(old["bids"])+len(old["actions"])
            # Compare JSON representations to account for tuples becoming arrays.
            expected=json.loads(json.dumps(trial.inspect(seed,side,old)))
            if expected!=event or ((new is not None)!=(event is not None or seed<start+trial.FULL)):
                raise ValueError("certificate or full-inference selection altered")
            if new is not None:
                base_match.leg(seed,side,mode,new)
                wanted=old["actions"] if not event else old["actions"][:event["step"]]+[event["new"]]
                if new["actions"]!=wanted or new["bids"]!=old["bids"]:
                    raise ValueError("full rerun not explained by certificate")
                stats["full_reruns"]+=1
                stats["rerun_actions"]+=len(new["bids"])+len(new["actions"])
            else:
                new=old
            current.append(new)
            a,b=outcomes(old,side)
            x,y=outcomes(new,side)
            dw+=x-a
            dn+=y-b
            if event:
                changed=event["old"]!=event["new"]
                if y<=0 or (not changed and (x!=a or y!=b)):
                    raise ArithmeticError("finish or score mismatch")
                stats["triggered"]+=1
                stats["changed"]+=changed
                stats["won_back"]+=x>a
                stats["lost"]+=x<a
                stats["gain"]+=max(0,y-b)
                stats["cost"]+=max(0,b-y)
                proof=event["proof"]
                events.append(dict(seed=seed,role="farmers" if side else "landlord",
                                   step=event["step"],changed=changed,
                                   before=proof["actions"][event["old"]],after=proof["actions"][event["new"]],
                                   v82_net=b,v83_net=y,change=y-b,won_back=x>a,lost=x<a,
                                   worlds=proof["worlds"],physical=proof["physical"],
                                   witnesses=len(proof["witnesses"])))
        groups[0].append(row["control"])
        groups[1].append(current)
        wp_delta.append(dw)
        net_delta.append(dn)
    summaries=[]
    for group in groups:
        r=paired.summary(group)
        # Never turn reused paths into latency measurements of a new model.
        r.pop("mean_us_candidate_opponent")
        for k,key in enumerate(("win_credit","team_net")):
            values=[sum(outcomes(g,j)[k] for j,g in enumerate(pair)) for pair in group]
            if r[key]!=v7_verify.estimate(values):
                raise ArithmeticError("independent interval calculation failed")
        summaries.append(r)
    wp,net=map(v7_verify.estimate,(wp_delta,net_delta))
    if (sum(net_delta)!=stats["gain"]-stats["cost"] or
            sum(wp_delta)!=stats["won_back"]-stats["lost"]):
        raise ArithmeticError("inconsistent change totals")
    return dict(protocol=v7_lock.digest(trial.LOCK),mode=mode,deals=count,stats=stats,events=events,
                v82=summaries[0],v83=summaries[1],delta_wp=wp,delta_net=net,
                demonstrated=wp["ci95"][0]>0 and net["ci95"][0]>=0,
                flip_deal_upper95_if_none=(zero_event_bound(count) if not stats["won_back"]+stats["lost"] else None),
                constant_observations=dict(wp=len(set(wp_delta))==1,net=len(set(net_delta))==1),
                note="Each unit averages the two swapped legs. Degenerate intervals do not imply equivalence.",
                resources=v7_audit.resources(monitoring),games_sha256=sha256(raw).hexdigest(),
                monitor_sha256=sha256(obs).hexdigest())


def audit(mode,root,write):
    trial.verify()
    if root:
        limit=min(90,trial.permit(root),int(trial.END-105-time()))
        if limit<=0:
            raise SystemExit("insufficient return time")
        signal.alarm(limit)
        trial.monitor()
    else:
        signal.alarm(90)
    names=[mode+suffix for suffix in (".jsonl",".monitor")]
    path=trial.DIR/(mode+".json")
    if write:
        data=[(root/"doudizhu"/"v83hold"/n).read_bytes() for n in names]
    else:
        data=[gzip.decompress((trial.DIR/(n+".gz")).read_bytes()) for n in names]
    result=evaluate(mode,*data,root)
    if write:
        for n,buf in zip(names,data):
            with (trial.DIR/(n+".gz")).open("xb") as f:
                f.write(gzip.compress(buf,mtime=0))
        with path.open("x") as f:
            f.write(paired.dumps(result))
    elif result!=json.loads(path.read_bytes()):
        raise ValueError("different holdout results")
    print(paired.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=trial.SCHEDULE)
    p.add_argument("--write",action="store_true")
    p.add_argument("--root",type=Path)
    args=p.parse_args()
    if args.write and args.root is None:
        p.error("--write requires --root")
    if args.root:
        os.setpriority(os.PRIO_PROCESS,0,19)
    audit(args.mode,args.root,args.write)
