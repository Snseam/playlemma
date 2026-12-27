"""Referee replay, hidden deal substitution and whole-deal statistics for V8.4."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import signal
from statistics import median
from time import time

from benchmarks.doudizhu import paired, v7_audit, v7_lock, v7_verify
from benchmarks.doudizhu.v8 import base_match, ceiling
from benchmarks.doudizhu.v8.v83.audit import outcomes, zero_event_bound
from benchmarks.doudizhu.v8.v84 import search, trial
from engines.doudizhu.proof import position
from projects.doudizhu.rules import DECK, State, cards, deal, remove
from research.doudizhu.trump_witness import verify


# Separate read-only audit dispatch. The original trial gate stays closed.
AUDIT_END = 1798320716
CHECKPOINT = {
    "games.jsonl": (512, "ff8b0bdc1c6c1c66cd52a122283e07ff91f57d9d384fb986ad9951ca7e905d02"),
    "monitor.jsonl": (33, "e145f2db1a77977c216c7df6ebef9adb7baa35d1fb6bae41e0ad58974bba7b31"),
}


def guard(root, start=False):
    if not root:
        return
    gate = json.loads((root/"gate.json").read_bytes())
    budget = min(85,gate["max_job_seconds"],int(AUDIT_END-time()-90))
    if (root/"STOP").exists() or gate["action"]!="run" or budget<1:
        raise SystemExit("audit closed")
    if start:
        signal.alarm(budget)
    trial.previous.monitor()


def checkpoint(name, raw):
    count, digest = CHECKPOINT[name]
    if len(raw.splitlines())!=count or sha256(raw).hexdigest()!=digest:
        raise ValueError("wrong source checkpoint: "+name)


def replay_prefix(state):
    """Recover the three 17-card hands. Bid and move labels must all be legal."""
    hands = [list(h) for h in state.hands]
    for seat, move in state.history:
        hands[seat].extend(move.cards)
    hands[state.landlord] = remove(hands[state.landlord], state.bottom)
    initial = tuple(tuple(sorted(h)) for h in hands)
    if any(len(h)!=17 for h in initial) or tuple(sorted(sum(initial,state.bottom)))!=DECK:
        raise ValueError("not a physical deal")
    g = State(initial,state.bottom,state.history[0][0])
    for seat, move in state.history:
        if seat!=g.turn:
            raise ValueError("wrong player in prefix")
        g = g.step(g.actions().index(move))
    if g!=state:
        raise ValueError("unreachable proposed deal")


def substitute(state):
    """Use an extreme legal split different from the actual hidden one, if possible."""
    v = state.actor()
    p = position(v)
    pool = remove(p.pool,p.reserved)
    a = next(i for i in range(3) if i not in (v.seat, v.landlord))
    for hand in (pool[:v.counts[a]],pool[-v.counts[a]:]):
        if hand!=state.hands[a]:
            hands = list(state.hands)
            hands[a] = hand
            hands[3-a-v.seat] = remove(p.pool,hand)
            alternate = replace(state,hands=tuple(hands))
            replay_prefix(alternate)
            if alternate.actor()!=v:
                raise ValueError("changed public information")
            return alternate


def inspect(seed, side, g, rows, totals, times):
    state = deal(seed)
    for i in g["bids"]:
        state = state.step(i)
    n = 0
    delayed = searched = False
    proof = None
    for step, i in enumerate(g["actions"]):
        ref = state
        v = ref.actor()
        state = state.step(i)
        if side!=int(v.seat!=v.landlord) or len(v.actions)<2 or not any(m.cards==v.hand for m in v.actions):
            continue
        totals["finish_available"] += 1
        if ceiling.constraints(v)[1]!="defer":
            continue
        pool = sum(v.counts)-len(v.hand)
        wait = v.actions[i].cards!=v.hand
        totals["deferrable"] += 1
        totals["delayed"] += wait
        delayed |= wait
        if proof:
            # These opportunities only exist on the V8.3 continuation after divergence.
            totals["after_divergence"] += 1
            continue
        row = dict(step=step, old=i, delayed=wait, lead=v.target is None, pool=pool)
        if v.target is None and pool>12:
            searched = True
            totals["searched"] += 1
            totals["searched_delayed"] += wait
            ns = rows[n]["search_ns"]
            if type(ns)!=int or ns<=0:
                raise ValueError("missing search duration")
            row["search_ns"] = ns
            times.append(ns)
            found = search.certificate(v)
            alt = substitute(ref)
            if alt:
                if search.certificate(alt.actor())!=found:
                    raise ValueError("certificate depends on hidden allocation")
                totals["hidden_replacements"] += 1
            if found:
                w, hypothesis, scores = found
                replay_prefix(hypothesis)
                if (hypothesis.actor()!=v or verify(hypothesis,w)!=scores
                        or search.certificate(hypothesis.actor())!=found):
                    raise ValueError("failed independent referee replay")
                row.update(new=w.finish, witness=asdict(w), hands=hypothesis.hands, points=scores)
                totals["counter_lines"] += sum(len(s) for j,s in scores.items() if j!=w.finish)
                proof = dict(seed=seed, side=side, step=step, pool=pool, seat=v.seat,
                             hand=cards(v.hand), enemy=w.owner, trump=cards(w.trump.cards),
                             tail=cards(remove(hypothesis.hands[w.owner],w.trump.cards)),
                             action_before=cards(v.actions[i].cards), changed=wait,
                             different_split=hypothesis.hands!=ref.hands)
        else:
            totals["response" if v.target is not None else "small_lead"] += 1
        if json.loads(json.dumps(row))!=rows[n]:
            raise ValueError("incorrect opportunity or certificate")
        n += 1
    if n!=len(rows):
        raise ValueError("spurious opportunity")
    totals["deferrable_games"] += bool(n)
    totals["delayed_games"] += delayed
    totals["lost_after_delay"] += delayed and outcomes(g,side)[0]==0
    totals["searched_games"] += searched
    return proof


def evaluate(raw, obs, root=None):
    monitoring = list(map(json.loads,obs.splitlines()))
    if (len(monitoring)<trial.N//16+1 or
            any(r["ci"] or r["load"]>24 or r["rss_peak_mib"]>1000 for r in monitoring)):
        raise ValueError("monitoring missing or failed")
    totals = Counter(changed=0, proofs=0, won_back=0, lost=0, gain=0, cost=0,
                     lower_multiplier=0, after_divergence=0, counter_lines=0,
                     searched_delayed=0, delayed=0, hidden_replacements=0)
    games, times, events, win, net = [[],[]], [], [], [], []
    seeds = range(trial.FIRST,trial.FIRST+trial.N)
    for seed, row in zip(seeds,map(json.loads,raw.splitlines()),strict=True):
        if root and (seed-trial.FIRST)%16==0:
            guard(root)
        if row["seed"]!=seed or row["control"][0]["bids"]!=row["control"][1]["bids"]:
            raise ValueError("mismatched pair or order")
        current = []
        dw = dn = 0
        for side, old, rows, new in zip(range(2),row["control"],row["events"],row["reruns"],strict=True):
            base_match.leg(seed,side,"bid123",old)
            totals["control_games"] += 1
            totals["control_actions"] += len(old["bids"])+len(old["actions"])
            proof = inspect(seed,side,old,rows,totals,times)
            if (new is not None)!=(bool(proof) or seed<trial.FIRST+trial.FULL):
                raise ValueError("full inference requirement violated")
            if new is not None:
                base_match.leg(seed,side,"bid123",new)
                want = old["actions"] if not proof else old["actions"][:proof["step"]]+[rows[-1]["new"]]
                if new["actions"]!=want or new["bids"]!=old["bids"]:
                    raise ValueError("unexpected change")
                totals["reruns"] += 1
                totals["rerun_actions"] += len(new["bids"])+len(new["actions"])
            else:
                new = old
            current.append(new)
            a, b = outcomes(old,side)
            x, y = outcomes(new,side)
            dw += x-a
            dn += y-b
            if proof:
                if y<=0 or (not proof["changed"] and b!=y):
                    raise ValueError("invalid finish")
                totals["proofs"] += 1
                totals["changed"] += proof["changed"]
                totals["won_back"] += x>a
                totals["lost"] += x<a
                totals["gain"] += max(0,y-b)
                totals["cost"] += max(0,b-y)
                totals["lower_multiplier"] += 0<y<b
                events.append(dict(proof,net_before=b,net_after=y,bombs_before=old["bombs"],
                                   bombs_after=new["bombs"]))
        games[0].append(row["control"])
        games[1].append(current)
        win.append(dw)
        net.append(dn)
    if sum(win)!=totals["won_back"]-totals["lost"] or sum(net)!=totals["gain"]-totals["cost"]:
        raise ArithmeticError("unaccounted change")
    summaries = []
    for group in games:
        stats = paired.summary(group)
        stats.pop("mean_us_candidate_opponent")
        for k,key in enumerate(("win_credit","team_net")):
            vals = [sum(outcomes(g,j)[k] for j,g in enumerate(pair)) for pair in group]
            if stats[key]!=v7_verify.estimate(vals):
                raise ArithmeticError("interval disagreement")
        summaries.append(stats)
    wp, score = map(v7_verify.estimate,(win,net))
    if any(paired._estimate([n/2 for n in xs])!=stat for xs,stat in ((win,wp),(net,score))):
        raise ArithmeticError("delta interval disagreement")
    return dict(protocol=v7_lock.digest(trial.LOCK), stats=totals, proofs=events,
                v83=summaries[0], v84=summaries[1], delta_wp=wp, delta_net=score,
                improved=wp["ci95"][0]>0 and score["ci95"][0]>=0,
                flip_deal_upper95_if_none=zero_event_bound(trial.N) if not totals["lost"]+totals["won_back"] else None,
                zero_variance=dict(win=len(set(win))==1,net=len(set(net))==1),
                search_cost_us=dict(total=sum(times)/1000,median=median(times)/1000 if times else None,
                                    maximum=max(times,default=0)/1000),
                resources=v7_audit.resources(monitoring), ci_workers=max(r["ci"] for r in monitoring),
                games_sha256=sha256(raw).hexdigest(), monitor_sha256=sha256(obs).hexdigest())


def audit(root, write):
    guard(root, start=True)
    trial.verify()
    names = ["games.jsonl","monitor.jsonl"]
    path = trial.DIR/"results.json"
    if write:
        data = [(root/"doudizhu"/"v84"/name).read_bytes() for name in names]
    else:
        data = [gzip.decompress((trial.DIR/(name+".gz")).read_bytes()) for name in names]
    for name, buf in zip(names,data,strict=True):
        checkpoint(name,buf)
    result = evaluate(*data,root)
    if write:
        guard(root)
        for name, buf in zip(names,data,strict=True):
            with (trial.DIR/(name+".gz")).open("xb") as f:
                f.write(gzip.compress(buf,mtime=0))
        with path.open("x") as f:
            f.write(paired.dumps(result))
    elif result!=json.loads(path.read_bytes()):
        raise ValueError("archived results changed")
    print(paired.dumps({k:v for k,v in result.items() if k!="proofs"}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.write and not args.root:
        p.error("--write needs --root")
    audit(args.root,args.write)
