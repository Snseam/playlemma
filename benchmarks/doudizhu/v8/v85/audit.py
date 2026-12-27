"""Referee and weight checks, whole-deal contrasts and leave-one sensitivity."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_audit, v7_bid, v7_lock, v7_verify
from benchmarks.doudizhu.v8 import base_match as base, ceiling, certified, guarded
from benchmarks.doudizhu.v8.v84.diagnose import classify, describe, parts
from benchmarks.doudizhu.v8.v85 import trial
from projects.doudizhu.rules import TRUMPS, deal

ROLES = ("landlord","farmers")
FIELDS = ("win","base","bomb","spring","net")
NAMES = ("v83","v85")


def replay(seed,side,record,candidate):
    """Recompute legal play, intervention contexts and every score component."""
    game = record["game"]
    base.leg(seed,side,"bid123",game)
    events = record["overrides"]
    if (len(events)!=game["changes"].get("win_advisor",0)
            or [e[0] for e in events]!=sorted({e[0] for e in events})):
        raise ValueError("incorrect advisor count or order")
    g = deal(seed)
    for i in game["bids"]:
        g = g.step(i)
    event_map = {e[0]:e for e in events}
    for i in game["actions"]:
        ply = len(g.history)
        if ply in event_map:
            v = g.actor()
            kind = ("lead" if v.target is None else
                    "partner" if v.leader!=v.landlord and v.seat!=v.landlord else "opponent")
            if (event_map.pop(ply)!=[ply,v.seat,kind,i] or side!=int(v.seat!=v.landlord)
                    or not 1<len(v.actions)<=32 or ceiling.constraints(v)[1]!="network"
                    or (candidate and kind=="opponent")):
                raise ValueError("inadmissible advisor event")
        g = g.step(i)
    if event_map:
        raise ValueError("event outside play")
    if g.landlord is None:
        return dict(parts(0,0,0,False),win=.5)
    bombs = sum(m.kind in TRUMPS for _,m in g.history)
    counts = Counter(s for s,m in g.history if m.cards)
    ll = g.winner==g.landlord
    spring = len(counts)==1 if ll else counts[g.landlord]==1
    won = int(side==int(not ll))
    amounts = parts(2*won-1,g.bid,bombs,spring)
    if amounts["net"]!=sum(x for s,x in enumerate(game["scores"]) if int(s!=g.landlord)==side):
        raise ArithmeticError("invalid signed score")
    return dict(amounts,win=won)


def first_difference(seed,side,old,new,check):
    """Only the first divergence has a common history. Subsequent actions can differ."""
    a,b = old["game"],new["game"]
    event = trial.trigger(old["overrides"])
    if a["bids"]!=b["bids"]:
        raise ValueError("auction changed")
    if not event:
        if a["actions"]!=b["actions"] or old["overrides"]!=new["overrides"]:
            raise ValueError("unexplained change on unexposed path")
        return None
    k = event[0]-len(a["bids"])
    if (a["actions"][:k]!=b["actions"][:k] or a["actions"][k]==b["actions"][k]
            or [e for e in old["overrides"] if e[0]<event[0]]!=
               [e for e in new["overrides"] if e[0]<event[0]]):
        raise ValueError("wrong first disagreement")
    g = deal(seed)
    calls = 0
    if check is not None:
        control, raw = certified.AuctionPolicy(),v7_bid.BidActor()
    for i in a["bids"]+a["actions"][:k]:
        if check is not None and g.turn==event[1]:
            if control.choose(g.actor())!=i:
                raise ArithmeticError("earlier seat action mismatch")
            # Force the recorded prefix into an independent raw actor's temporal cache.
            raw.choose(g.actor(),(i,))
            calls += 1
        g = g.step(i)
    v = g.actor()
    if (v.seat!=event[1] or int(v.seat!=v.landlord)!=side or v.target is None
            or v.allies(v.seat,v.leader) or ceiling.constraints(v)[1]!="network"):
        raise ValueError("change outside the registered context")
    if check is not None:
        if (control.choose(v)!=a["actions"][k] or control.reason!="win_advisor"
                or raw.choose(v)!=b["actions"][k]):
            raise ArithmeticError("first difference not reproduced")
        check["changed_seats"] += 1
        check["prefix_v83_choices"] += calls
        check["first_choices"] += 2
    return dict(seed=seed,role=ROLES[side],seat=v.seat,step=k,target=describe(v.target),
                before=describe(v.actions[a["actions"][k]]),after=describe(v.actions[b["actions"][k]]))


def sample(seed,side,record,candidate,check):
    # Independent implementation: intercept the reviewer itself in unmodified V8.3.
    review = guarded.review
    def filtered(scores,v):
        if candidate and v.target is not None and not v.allies(v.seat,v.leader):
            return None
        return review(scores,v)

    with patch.object(base.play,"AuctionPolicy",certified.AuctionPolicy), patch.object(guarded,"review",filtered):
        g = base.leg(seed,side,"bid123")
    g["time_ns"] = record["game"]["time_ns"]
    if g!=record["game"]:
        raise ArithmeticError("sample inference mismatch")
    check["sample_games"] += 1
    check["sample_choices"] += len(g["bids"])+len(g["actions"])


def leave_one(values):
    """The smallest retained mean drops the largest contribution and vice versa."""
    result = {}
    for key,fn in (("minimum",max),("maximum",min)):
        i = values.index(fn(values))
        reduced = [(x/2) for j,x in enumerate(values) if i!=j]
        result[key] = dict(dropped_seed=trial.FIRST+i, **paired._estimate(reduced))
    return result


def contrast(sums):
    estimate = v7_verify.estimate(sums)
    if estimate!=paired._estimate([x/2 for x in sums]):
        raise ArithmeticError("inconsistent per-deal intervals")
    return dict(estimate,total=sum(sums),leave_one=leave_one(sums))


def statistics(legs,amounts):
    result = paired.summary(legs)
    result.pop("mean_us_candidate_opponent")
    for metric,key in (("win","win_credit"),("net","team_net")):
        values = [sum(s[metric] for s in row) for row in amounts]
        if v7_verify.estimate(values)!=result[key]:
            raise ArithmeticError("inconsistent summary")
        result[key]["leave_one"] = leave_one(values)
    groups = defaultdict(Counter)
    for row in amounts:
        group = groups[classify(*(s["net"] for s in row))]
        group["deals"] += 1
        for s in row:
            group.update({k:s[k] for k in FIELDS if k!="win"})
    result["outcomes"] = groups
    result["roles"] = {}
    for side,role in enumerate(ROLES):
        series = [r[side] for r in amounts if r[side]["net"]]
        result["roles"][role] = dict(contracts=len(series),wins=sum(s["win"] for s in series),
                                      **{k:paired._estimate([s[k] for s in series]) for k in FIELDS})
    return result


def evaluate(raw,obs,root=None,check=None):
    monitor = list(map(json.loads,obs.splitlines()))
    if len(monitor)<trial.N//16+1 or any(m["ci"] or m["load"]>24 or m["rss_peak_mib"]>1000 for m in monitor):
        raise ValueError("incomplete resource logs")
    games, scores = [[],[]],[[],[]]
    events, counters = [], Counter()
    role_counts = defaultdict(Counter)
    for seed,data in zip(range(trial.FIRST,trial.FIRST+trial.N),raw.splitlines(),strict=True):
        trial.guard(root,monitor=(seed-trial.FIRST)%16==0)
        row = json.loads(data)
        if row["seed"]!=seed or row["control"][0]["game"]["bids"]!=row["control"][1]["game"]["bids"]:
            raise ValueError("deal order or auction mismatch")
        for group in games+scores:
            group.append([])
        for side,old,fresh in zip(range(2),row["control"],row["reruns"],strict=True):
            trigger = trial.trigger(old["overrides"])
            if bool(fresh)!=(bool(trigger) or seed<trial.FIRST+trial.FULL):
                raise ValueError("missing or extra rerun")
            for j,r in enumerate((old,fresh or old)):
                g = r["game"]
                games[j][-1].append(g)
                scores[j][-1].append(replay(seed,side,r,bool(j)))
                if not j or fresh:
                    counters[NAMES[j]+"_full_games"] += 1
                    counters[NAMES[j]+"_steps"] += len(g["actions"])+len(g["bids"])
                if check is not None and (seed-trial.FIRST)%trial.STRIDE==0:
                    sample(seed,side,r,bool(j),check)
            event = first_difference(seed,side,old,fresh or old,check)
            if event:
                a,b = [s[-1][side] for s in scores]
                events.append(dict(event,old=a,new=b))
                stats = role_counts[ROLES[side]]
                stats["changed"] += 1
                stats["won_back"] += b["win"]>a["win"]
                stats["lost"] += b["win"]<a["win"]
                for key in FIELDS:
                    stats[key] += b[key]-a[key]
    if check is not None and check["changed_seats"]!=len(events):
        raise ArithmeticError("missing first-difference checks")
    reports = {name:statistics(g,s) for name,g,s in zip(NAMES,games,scores,strict=True)}
    def total(r,key):
        return sum(s[key] for s in r)
    delta = {key:contrast([total(b,key)-total(a,key) for a,b in zip(*scores,strict=True)])
             for key in FIELDS}
    for key in FIELDS:
        if delta[key]["total"]!=sum(s[key] for s in role_counts.values()):
            raise ArithmeticError("unaccounted changes")
    roles = {}
    for side,role in enumerate(ROLES):
        roles[role] = {k:paired._estimate([b[side][k]-a[side][k] for a,b in zip(*scores,strict=True)
                                          if a[side]["net"]]) for k in FIELDS}
    def loss_bombs(r):
        return total(r,"bomb") if all(s["net"]<0 for s in r) else 0
    delta["both_lost_bomb"] = contrast([loss_bombs(b)-loss_bombs(a) for a,b in zip(*scores,strict=True)])
    primary = delta["net"]["ci95"][0]>0
    return dict(protocol=v7_lock.digest(trial.LOCK),**reports,delta=delta,by_role=roles,
                changed_by_role=role_counts,events=events,counters=counters,net_passed=primary,
                joint_passed=primary and delta["win"]["ci95"][0]>=0,
                resources=v7_audit.resources(monitor),ci_peak=max(m["ci"] for m in monitor),
                games_sha256=sha256(raw).hexdigest(),monitor_sha256=sha256(obs).hexdigest())


def report(root,write,weights):
    trial.guard(root,105)
    trial.verify()
    names = ("games.jsonl","monitor.jsonl")
    if write:
        data = [(root/"doudizhu"/"v85"/name).read_bytes() for name in names]
    else:
        data = [gzip.decompress((trial.DIR/(name+".gz")).read_bytes()) for name in names]
    checks = Counter() if weights else None
    result = evaluate(*data,root,checks)
    trial.guard(root)
    reports = {"results.json":result}
    if weights:
        reports["checks.json"] = dict(checks,source=result["games_sha256"])
    if write:
        for name,buf in zip(names,data,strict=True):
            with (trial.DIR/(name+".gz")).open("xb") as f:
                f.write(gzip.compress(buf,mtime=0))
    for name,stats in reports.items():
        path = trial.DIR/name
        if write:
            with path.open("x") as f:
                f.write(paired.dumps(stats))
        elif json.loads(path.read_bytes())!=stats:
            raise ValueError("archive mismatch "+name)
    print(paired.dumps(dict(checks=checks,**{k:v for k,v in result.items() if k!="events"})))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--weights",action="store_true")
    args = p.parse_args()
    if args.write and not (args.root and args.weights):
        p.error("archive requires --root and --weights")
    report(args.root,args.write,args.weights)
