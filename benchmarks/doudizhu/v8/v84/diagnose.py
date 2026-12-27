"""Account for each V8.3 / original HyperDou-Net mirrored pair. No new play."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.doudizhu import paired, v7_bid
from benchmarks.doudizhu.v8 import ceiling, certified
from benchmarks.doudizhu.v8.v84 import audit, trial
from projects.doudizhu.rules import TRUMPS, cards, deal, settle

PARTS = ("base", "bomb", "spring", "net")


def parts(sign, bid, bombs, spring):
    """Use the signed two-seat team stake. Allocate the interaction to spring."""
    base = 2*bid*sign
    raised = base * 2**bombs
    return dict(base=base, bomb=raised-base, spring=raised*int(spring),
                net=raised*(1+int(spring)))


def describe(move):
    return [move.label, *cards(move.cards)]


def play_record(seed, side, game):
    """Replay recorded actions. Value the first available immediate exit left untaken."""
    g = deal(seed)
    for i in game["bids"]:
        g = g.step(i)
    delayed = []
    for step, i in enumerate(game["actions"]):
        v = g.actor()
        finish = next((j for j,m in enumerate(v.actions) if m.cards==v.hand), None)
        if finish is not None and v.actions[i].cards!=v.hand:
            team = int(v.seat!=v.landlord)
            now = settle(g.step(finish))["scores"][v.landlord]*(1-2*team)
            delayed.append(dict(step=step, by="candidate" if side==team else "original",
                                immediate=now, realised=game["scores"][v.landlord]*(1-2*team),
                                exit=describe(v.actions[finish]), played=describe(v.actions[i]),
                                defer=ceiling.constraints(v)[1]=="defer"))
        g = g.step(i)
    if g.bid!=game["bid"] or g.landlord!=game["landlord"] or settle(g)["scores"]!=game["scores"]:
        raise ValueError("invalid contract or settlement")
    if g.landlord is None:
        return dict(parts(0,0,0,False), bombs=[], spring_kind=None, delayed=[], winner=None)
    bombs = [dict(seat=s, move=describe(m), step=t)
             for t,(s,m) in enumerate(g.history[len(game["bids"]):]) if m.kind in TRUMPS]
    landlord_win = g.winner==g.landlord
    lead = sum(bool(m.cards) for seat,m in g.history if seat==g.landlord)
    replies = sum(bool(m.cards) for seat,m in g.history if seat!=g.landlord)
    spring = ("spring" if landlord_win and replies==0 else
              "reverse" if not landlord_win and lead==1 else None)
    sign = 1 if int(not landlord_win)==side else -1
    result = parts(sign,g.bid,len(bombs),spring is not None)
    if len(bombs)!=game["bombs"] or result["net"]!=(1-2*side)*game["scores"][g.landlord]:
        raise ArithmeticError("multipliers do not reproduce the referee score")
    return dict(result, bombs=bombs, spring_kind=spring, delayed=delayed,
                winner="landlord" if landlord_win else "farmers")


def classify(x, y):
    if x==y==0:
        return "draw"
    if x>0 and y>0:
        return "both_won"
    if x<0 and y<0:
        return "both_lost"
    if not x*y:
        raise ValueError("unmatched draw")
    if x+y==0:
        return "split_cancel"
    return "split_gain" if x+y>0 else "split_cost"


def departure(seed, games):
    """Before this move both actors have identical public and own-card histories."""
    a, b = games
    if a["bids"]!=b["bids"]:
        raise ValueError("different auctions")
    if a["actions"]==b["actions"]:
        if a["changes"] or b["changes"]:
            raise ValueError("unexplained intervention in identical paths")
        return None
    state = deal(seed)
    for i in a["bids"]:
        state = state.step(i)
    for step, (x,y) in enumerate(zip(a["actions"],b["actions"])):
        if x!=y:
            break
        state = state.step(x)
    else:
        raise ValueError("one terminal leg cannot be a strict prefix of the other")
    v = state.actor()
    side = int(v.seat!=v.landlord)
    i, j = (y,x) if side else (x,y)
    forced = certified.guard(v)
    allowed, reason = ceiling.constraints(v)
    if forced is not None:
        allowed, reason = (forced,), "counterexample"
    if allowed is None and reason=="network":
        reason = "win_advisor"
    if (not games[side]["changes"].get(reason) or
            (allowed is not None and (i not in allowed or j in allowed))):
        raise ValueError("first difference is inconsistent with V8.3")
    target = ("lead" if v.target is None else
              "partner" if v.allies(v.seat,v.leader) else "opponent")
    return dict(step=step, seat=v.seat, side=side, reason=reason, context=target,
                hand=cards(v.hand), target=describe(v.target) if v.target else None,
                candidate=describe(v.actions[i]), original=describe(v.actions[j]),
                could_finish=any(m.cards==v.hand for m in v.actions))


def check_policy(seed, games, first):
    """Optional weight-dependent replay of just the diverging seat's two histories."""
    candidate, original = certified.AuctionPolicy(), v7_bid.BidActor()
    g = deal(seed)
    n = 0
    side = first["side"]
    steps = games[0]["bids"]+games[0]["actions"][:first["step"]]
    for i in steps:
        if g.turn==first["seat"]:
            if candidate.choose(g.actor())!=i or original.choose(g.actor())!=i:
                raise ArithmeticError("earlier decision changed")
            n += 1
        g = g.step(i)
    if (g.turn!=first["seat"] or candidate.choose(g.actor())!=games[side]["actions"][first["step"]]
            or original.choose(g.actor())!=games[1-side]["actions"][first["step"]]
            or candidate.reason!=first["reason"]):
        raise ArithmeticError("different first decision")
    return 2*(n+1)


def analyse_pair(seed, games):
    legs = [play_record(seed,side,g) for side,g in enumerate(games)]
    delta = {key:sum(g[key] for g in legs) for key in PARTS}
    group = classify(*(g["net"] for g in legs))
    first = departure(seed,games)
    if not first and (delta["net"] or group not in ("draw","split_cancel")):
        raise ArithmeticError("identical paths did not cancel")
    return dict(seed=seed, bid=games[0]["bid"], group=group, legs=legs, first=first, **delta)


def summary(rows):
    """Tally signed components and gross losses after pairing, counting each deal once."""
    bins = {key:defaultdict(Counter) for key in (
        "outcome","bid","winner","first_reason","first_role","first_context",
        "first_could_finish","delay_by","first_outcome","delay_outcome","split_multiplier")}
    all_deals = Counter()
    delayed = defaultdict(Counter)
    events = Counter()
    for r in rows:
        a, b = r["legs"]
        first = r["first"]
        net = r["net"]
        bucket = r["group"]
        reason = first["reason"] if first else "same"
        labels = set()
        for leg in (a,b):
            events["bombs"] += len(leg["bombs"])
            if leg["spring_kind"]:
                events[leg["spring_kind"]] += 1
            # Count only the first bypass of a terminal action per leg for payoff.
            for key in ("candidate","original"):
                waits = [m for m in leg["delayed"] if m["by"]==key]
                if not waits:
                    continue
                labels.add(key)
                waits0 = waits[0]
                d = delayed[key]
                d["moves"] += len(waits)
                d["games"] += 1
                d["won"] += waits0["realised"]>0
                d["defer_moves"] += sum(m["defer"] for m in waits)
                d["immediate"] += waits0["immediate"]
                d["realised"] += waits0["realised"]
                d["actual_minus_immediate"] += waits0["realised"]-waits0["immediate"]
        delay = "+".join(sorted(labels)) or "neither"
        role = "same" if not first else ("farmers" if first["side"] else "landlord")
        keys = dict(outcome=bucket, bid=str(r["bid"]), first_reason=reason, first_role=role,
                    first_context=first["context"] if first else "same",
                    first_could_finish=str(first["could_finish"]) if first else "same",
                    delay_by=delay, first_outcome=reason+"/"+bucket, delay_outcome=delay+"/"+bucket,
                    winner="/".join(g["winner"] or "draw" for g in (a,b)))
        if bucket.startswith("split_"):
            keys["split_multiplier"] = ("equal" if not net else
                                       "candidate_win_bigger" if net>0 else "candidate_loss_bigger")
        values = dict(deals=1,positive=int(net>0),negative=int(net<0),zero=int(net==0),
                      gains=max(0,net),costs=max(0,-net),divergent=int(bool(first)),
                      **{k:r[k] for k in PARTS})
        all_deals.update(values)
        for table,key in keys.items():
            bins[table][key].update(values)
    for table, groups in bins.items():
        total = Counter()
        for group in groups.values():
            total.update(group)
        if table!="split_multiplier" and total!=all_deals:
            raise ArithmeticError("incomplete partition: "+table)
    if all_deals["net"]!=all_deals["base"]+all_deals["bomb"]+all_deals["spring"]:
        raise ArithmeticError("signed decomposition mismatch")
    return dict(total=all_deals,groups=bins,delays=delayed,multipliers=events,
                per_game={k:paired._estimate([r[k]/2 for r in rows]) for k in PARTS},
                negative_seeds=[r["seed"] for r in rows if r["net"]<0],
                positive_seeds=[r["seed"] for r in rows if r["net"]>0])


def report(root=None, policy=False, write=False):
    audit.guard(root,start=True)
    trial.verify()
    raw = gzip.decompress((trial.DIR/"games.jsonl.gz").read_bytes())
    audit.checkpoint("games.jsonl",raw)
    ref = json.loads((trial.DIR/"results.json").read_bytes())
    if ref["games_sha256"]!=sha256(raw).hexdigest():
        raise ValueError("wrong reference")
    records = []
    checked = 0
    for seed, data in zip(range(trial.FIRST,trial.FIRST+trial.N),raw.splitlines(),strict=True):
        if (seed-trial.FIRST)%16==0:
            audit.guard(root)
        src = json.loads(data)
        if src["seed"]!=seed:
            raise ValueError("wrong order")
        r = analyse_pair(seed,src["control"])
        if policy and r["first"]:
            checked += check_policy(seed,src["control"],r["first"])
        records.append(r)
    stats = summary(records)
    if (stats["per_game"]["net"]!=ref["v83"]["team_net"]
            or stats["delays"]["candidate"]["defer_moves"]!=ref["stats"]["delayed"]):
        raise ArithmeticError("control disagrees with audit")
    lines = b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode()
                     for r in records)
    stats.update(source=ref["games_sha256"],rows_sha256=sha256(lines).hexdigest(),
                 note="Post-hoc V8.3 mirrored sums, 2 games per deal. Group associations only.")
    details = trial.DIR/"pairs.jsonl.gz"
    output = trial.DIR/"diagnosis.json"
    audit.guard(root)
    if write:
        with details.open("xb") as f:
            f.write(gzip.compress(lines,mtime=0))
        with output.open("x") as f:
            f.write(paired.dumps(stats))
    elif gzip.decompress(details.read_bytes())!=lines or json.loads(output.read_bytes())!=stats:
        raise ValueError("diagnostic mismatch")
    print(paired.dumps(dict(total=stats["total"],outcome=stats["groups"]["outcome"],
                            first=stats["groups"]["first_reason"],delays=stats["delays"],
                            checks_with_weights=checked,sha256=stats["rows_sha256"])))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--policy",action="store_true")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.write and not args.root:
        p.error("--write requires --root")
    report(args.root,args.policy,args.write)
