"""Direct V8.1 vs HyperDou-Net v1.0, under both fixed and their shared bid123 auction."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import perf_counter_ns

from benchmarks.doudizhu import hyper, paired, v7_audit, v7_bid, v7_local, v7_lock
from benchmarks.doudizhu.v8 import guarded, league, play
from projects.doudizhu.rules import TRUMPS, deal, settle

DIR = league.HERE / "base"
FIRST = {"fixed": 85000001, "bid123": 85010001}
N = 768


def protocol():
    return dict(first=FIRST, deals_per_mode=N, games_per_deal=2, original="HyperDou-Net v1.0",
                candidate="V8.1", pilot=[84990001,84990004], inherited=v7_lock.digest(league.LOCK),
                sha256={Path(p).name: v7_lock.digest(Path(p))
                        for p in (__file__,play.__file__,v7_bid.__file__)},
                inference="Same two per-deal gates as V8.1, report each mode separately. "
                          "All-pass draws count 0.5 wins, 0 net. No extension or tuning.",
                switch="Both parties use the same bid123 bidder, or fixed one by seed mod 3. "
                       "Each side independently makes its own public play decisions. "
                       "Separate reports, no win pooling. Model latency excludes common auction.",
                compute="One process nice 19, 600s per mode. No equal-time constraint.")


def leg(seed, side, mode, old=None):
    state = deal(seed)
    seats = [None, None, None]
    bids, moves = [], []
    times, turns, changes = [0, 0], [0, 0], Counter()
    while state.turn is not None and state.landlord is None:
        if old is not None:
            i = old["bids"][len(bids)]
        elif mode == "fixed":
            i = int(state.turn == seed % 3)
        else:
            # No party assignment until the auction is complete.
            seats[state.turn] = play.AuctionActor()
            i = seats[state.turn].choose(state.actor())
        bids.append(i)
        state = state.step(i)
    if mode == "fixed" and (state.landlord != seed % 3 or state.bid != 1):
        raise ValueError("invalid contract")
    if old is None:
        for seat, bidder in enumerate(seats):
            if int(seat != state.landlord) == side:
                p = guarded.Policy() if mode == "fixed" else play.AuctionPolicy()
                if bidder is not None:
                    # The calling seat keeps exactly its own temporal cache.
                    p.actor = bidder
                seats[seat] = p
            elif bidder is None:
                seats[seat] = hyper.Actor() if mode == "fixed" else v7_bid.BidActor()
    while state.turn is not None:
        v = state.actor()
        team = int(v.seat != v.landlord)
        if old is None:
            policy = seats[v.seat]
            start = perf_counter_ns()
            i = policy.choose(v)
            times[team] += perf_counter_ns() - start
            if team == side and policy.actor.overridden:
                changes[policy.reason] += 1
        else:
            i = old["actions"][len(moves)]
        turns[team] += 1
        moves.append(i)
        state = state.step(i)
    record = dict(landlord=state.landlord, bids=bids, bid=state.bid, actions=moves,
                  scores=settle(state)["scores"], turns=turns, time_ns=times, changes=changes,
                  bombs=sum(m.kind in TRUMPS for _,m in state.history))
    if old is not None:
        record.update(time_ns=old["time_ns"], changes=old["changes"])
        if (old != record or any((t>0) != bool(n) for t,n in zip(record["time_ns"],turns,strict=True))
                or sum(record["changes"].values()) > turns[side]):
            raise ValueError("invalid replay")
    return record


def check(rows, mode, pilot=False):
    start, n = (84990001,4) if pilot else (FIRST[mode],N)
    if [r["seed"] for r in rows] != list(range(start,start+n)):
        raise ValueError("missing, repeated or out-of-order deals")
    changed = Counter()
    contracts, patterns = Counter(), Counter()
    for r in rows:
        a,b = r["pair"]
        if a["bids"] != b["bids"] or a["landlord"] != b["landlord"]:
            raise ValueError("different contract")
        for side, recorded in enumerate((a,b)):
            leg(r["seed"],side,mode,recorded)
            changed.update(recorded["changes"])
        contracts[a["bid"]] += 1
        if a["landlord"] is not None:
            l = a["landlord"]
            patterns[int(a["scores"][l]>0)+int(b["scores"][l]<0)] += 1
        if (a["actions"] == b["actions"]) != (not a["changes"] and not b["changes"]):
            raise ValueError("unexplained base-policy divergence")
    return dict(paired.summary([r["pair"] for r in rows]), changes=dict(changed),
                bids={str(k):v for k,v in contracts.items()}, wins_per_nondraw_pair={str(k):v for k,v in patterns.items()})


def run(mode, folder, stop, deadline, pilot):
    signal.alarm(600)
    os.setpriority(os.PRIO_PROCESS,0,19)
    folder.mkdir(exist_ok=True)
    start, n = (84990001,4) if pilot else (FIRST[mode],N)
    path = folder / f"{mode}.jsonl"
    done = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    if [r["seed"] for r in done] != list(range(start,start+len(done))) or len(done) >= n:
        raise ValueError("already finished or inconsistent prefix")
    with path.open("a",buffering=1) as log, (folder/f"{mode}.monitor").open("a",buffering=1) as monitor:
        for i in range(len(done),n):
            league.alive(stop,deadline)
            if i % 16 == 0 or i == len(done):
                sample = v7_local.snapshot()
                print(json.dumps(sample),file=monitor)
                if sample["load"] > 24 or sample["rss_peak_mib"] > 1000:
                    raise SystemExit("host resource limit")
            games = [leg(start+i,side,mode) for side in range(2)]
            print(json.dumps(dict(seed=start+i,pair=games),separators=(",",":")),file=log)
            if (i+1) % 128 == 0:
                print(mode, i+1, "pairs", flush=True)
        print(json.dumps(v7_local.snapshot()),file=monitor)
    if pilot:
        print(paired.dumps(check(list(map(json.loads,path.read_bytes().splitlines())),mode,True)))


def report(mode, folder=None):
    raw, obs = [(folder/(mode+ext)).read_bytes() if folder else
                gzip.decompress((DIR/(mode+ext+".gz")).read_bytes()) for ext in (".jsonl",".monitor")]
    result = dict(stats=check(list(map(json.loads,raw.splitlines())),mode),
                  resources=v7_audit.resources(list(map(json.loads,obs.splitlines()))),
                  games_sha256=sha256(raw).hexdigest(), monitor_sha256=sha256(obs).hexdigest())
    if folder:
        for ext,data in ((".jsonl.gz",raw),(".monitor.gz",obs)):
            with (DIR / (mode+ext)).open("xb") as f:
                f.write(gzip.compress(data,mtime=0))
        with (DIR/(mode+".json")).open("x") as f:
            f.write(paired.dumps(result))
    elif result != json.loads((DIR/(mode+".json")).read_bytes()):
        raise ValueError("altered results")
    print(paired.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pilot","freeze","run","archive","check"))
    parser.add_argument("mode", choices=FIRST, nargs="?")
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--deadline",type=int)
    parser.add_argument("--stop",type=Path)
    args = parser.parse_args()
    league.verify()
    lock = DIR / "protocol.json"
    if args.task == "freeze":
        DIR.mkdir()
        with lock.open("x") as f:
            f.write(paired.dumps(protocol()))
    if args.task != "pilot" and json.loads(lock.read_bytes()) != protocol():
        raise ValueError("protocol drift")
    if args.task in ("run","pilot"):
        run(args.mode,args.folder,args.stop,args.deadline,args.task=="pilot")
    elif args.task in ("check","archive"):
        report(args.mode,args.folder if args.task=="archive" else None)
