"""V8.6 referee, independent scope reconstruction, hidden substitutions and weights."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_audit, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, ceiling, certified, guarded
from benchmarks.doudizhu.v8.v84.audit import substitute
from benchmarks.doudizhu.v8.v85 import audit as previous
from benchmarks.doudizhu.v8.v85.audit import FIELDS, ROLES
from benchmarks.doudizhu.v8.v86 import policy, trial
from projects.doudizhu.rules import TRUMPS, cards, deal, plays

NAMES = ("v83","v86")


def matches(v):
    """Use legal trump generation, independent of the model's own count test."""
    return (v.target is not None and not v.allies(v.seat,v.leader)
            and 1<len(v.actions)<=32 and bool(plays(v.hand,"bomb")))


def breaks(hand,move):
    if move.kind in TRUMPS:
        return False
    return any(set(m.cards).intersection(move.cards) for m in plays(hand,"bomb"))


def scope(seed,side,record,candidate,stats):
    game = record["game"]
    g = deal(seed)
    for i in game["bids"]:
        g = g.step(i)
    allowed = []
    name = NAMES[int(candidate)]
    for i in game["actions"]:
        if int(g.turn!=g.landlord)==side and g.target is not None:
            v = g.actor()
            if matches(v) and ceiling.constraints(v)[1]=="network":
                allowed.append(len(v.history))
                stats[name+"_window_breaks"] += breaks(v.hand,v.actions[i])
        g = g.step(i)
    if allowed!=record["eligible"]:
        raise ValueError("incorrect review window")
    eligible_events = [e for e in record["overrides"] if e[0] in allowed]
    if candidate and eligible_events:
        raise ValueError("review still enabled in excluded window")
    stats[name+"_windows"] += len(allowed)
    stats[name+"_window_games"] += bool(allowed)
    stats[name+"_opponent_overrides"] += sum(e[2]=="opponent" for e in record["overrides"])
    stats[name+"_eligible_overrides"] += len(eligible_events)


def filtered(record):
    # V8.5's common-prefix checker expects the first opponent override. Present
    # only eligible overrides to it after independently validating the full trace.
    return dict(record,overrides=[e for e in record["overrides"] if e[0] in record["eligible"]])


def first_difference(seed,side,old,new,checks):
    event = trial.trigger(old)
    if not event:
        if old["overrides"]!=new["overrides"]:
            raise ValueError("unexposed trace mismatch")
    elif [e for e in old["overrides"] if e[0]<event[0]]!=[e for e in new["overrides"] if e[0]<event[0]]:
        raise ValueError("common prefix mismatch")
    row = previous.first_difference(seed,side,filtered(old),filtered(new),checks)
    if row is None:
        return None
    game = old["game"]
    g = deal(seed)
    for i in game["bids"]+game["actions"][:row["step"]]:
        g = g.step(i)
    v = g.actor()
    if not matches(v) or not policy.window(v):
        raise ValueError("unregistered intervention")
    alternate = substitute(g)
    if alternate and (v!=alternate.actor() or not policy.window(alternate.actor())):
        raise ArithmeticError("private cards changed review decision")
    a,b = [v.actions[r["game"]["actions"][row["step"]]] for r in (old,new)]
    return dict(row,trumps=[cards(m.cards) for m in plays(v.hand,"bomb")],
                break_before=breaks(v.hand,a),break_after=breaks(v.hand,b),
                substituted=alternate is not None)


def recheck_substituted(seed,old,new,event,checks):
    """Act on a distinct feasible split, retaining only the responding seat's cache."""
    g = deal(seed)
    actor = policy.AuctionPolicy()
    game = old["game"]
    for i in game["bids"]+game["actions"][:event["step"]]:
        if g.turn==event["seat"] and actor.choose(g.actor())!=i:
            raise ArithmeticError("unexpected V8.6 prefix")
        g = g.step(i)
    alt = substitute(g)
    if alt is not None:
        if actor.choose(alt.actor())!=new["game"]["actions"][event["step"]]:
            raise ArithmeticError("different action after substitution")
        checks["substituted_choices"] += 1


def sample(seed,side,record,candidate,check):
    # Independently disable only the reviewer using the referee's bomb list.
    review = guarded.review
    def filtered_review(scores,v):
        if candidate and matches(v):
            return None
        return review(scores,v)

    with patch.object(base.play,"AuctionPolicy",certified.AuctionPolicy), patch.object(guarded,"review",filtered_review):
        g = base.leg(seed,side,"bid123")
    g["time_ns"] = record["game"]["time_ns"]
    if g!=record["game"]:
        raise ArithmeticError("sample inference mismatch")
    check["sample_games"] += 1
    check["sample_choices"] += len(g["bids"])+len(g["actions"])


def remap(estimate):
    """The previous statistical helper labels deletions relative to its own first seed."""
    for extreme in estimate["leave_one"].values():
        extreme["dropped_seed"] += trial.FIRST-previous.trial.FIRST
    return estimate


def statistics(legs,amounts):
    stats = previous.statistics(legs,amounts)
    for key in ("win_credit","team_net"):
        remap(stats[key])
    return stats


def contrast(sums):
    return remap(previous.contrast(sums))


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
            trigger = trial.trigger(old)
            if bool(fresh)!=(bool(trigger) or seed<trial.FIRST+trial.FULL):
                raise ValueError("missing or extra rerun")
            for j,r in enumerate((old,fresh or old)):
                g = r["game"]
                games[j][-1].append(g)
                scores[j][-1].append(previous.replay(seed,side,r,False))
                scope(seed,side,r,bool(j),counters)
                if not j or fresh:
                    counters[NAMES[j]+"_full_games"] += 1
                    counters[NAMES[j]+"_steps"] += len(g["actions"])+len(g["bids"])
                if check is not None and (seed-trial.FIRST)%trial.STRIDE==0:
                    sample(seed,side,r,bool(j),check)
            event = first_difference(seed,side,old,fresh or old,check)
            if event:
                if check is not None:
                    recheck_substituted(seed,old,fresh,event,check)
                for field in ("break_before","break_after","substituted"):
                    counters[field] += event[field]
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
        data = [(root/"doudizhu"/"v86"/name).read_bytes() for name in names]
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
