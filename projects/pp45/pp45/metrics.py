"""Paired scoring. Two seat-swapped games constitute ONE independent deal."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import fmean

from .arena import save


def interval(values, draws=10000, seed=98463):
    """Percentile bootstrap by shuffled deal, without splitting seat pairs."""
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [round(means[int(draws*q)], 3) for q in (.025, .975)]


def describe(games, name):
    pairs = defaultdict(list)
    wins = net = first = bombs = opp_bombs = shuts = losses = 0
    decisions = forced = 0
    for g in games:
        if name not in g["players"]:
            continue
        me = g["players"].index(name)
        score = g["scores"][me]
        wins += g["winner"] == me
        first += g["first"] == me
        net += score
        bombs += g["bombs"][me]
        opp_bombs += g["bombs"][1 - me]
        shuts += len(g["left"][1 - me]) == 15
        losses += len(g["left"][me]) == 15
        for move in g["moves"]:
            if move["seat"] == me:
                if move["source"] == "forced":
                    forced += 1
                else:
                    decisions += 1
        pairs[g["seed"]].append((me, score))
    if not pairs or any(sorted(s for s,_ in v) != [0,1] for v in pairs.values()):
        raise ValueError("Incomplete seat swap for " + name)
    values = [fmean(score for _,score in pair) for pair in pairs.values()]
    n = len(values)*2
    return dict(games=n, deals=n//2, wins=wins, win_pct=round(100*wins/n,2),
                first=first, net=net, mean=round(net/n,4), ci95=interval(values),
                pair_wdl=[sum(x>0 for x in values),values.count(0),sum(x<0 for x in values)],
                min_leave_one_out=round((sum(values)-max(values))/(len(values)-1),4) if len(values)>1 else None,
                bombs=bombs, opp_bombs=opp_bombs, full_shut=shuts, shut_by=losses,
                model_decisions=decisions, forced=forced)


def summary(root):
    config = json.loads((root/"config.json").read_text())
    games = json.loads((root/"games.json").read_text())
    costs = Counter()
    for f in (root/"calls").glob("*.json"):
        row = json.loads(f.read_text())
        costs.update(row["usage"])
        costs.update(calls=1, retries=len(row["errors"]))
    return {"summary": {p: describe(games, p) for p in config["players"]},
            "recorded_usage": dict(costs)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directories",type=Path,nargs="+")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    for root in args.directories:
        data=summary(root)
        if args.write:
            save(root/"summary.json",data)
        print(root)
        for p,stats in data["summary"].items():
            print(p,stats)
        print(data["recorded_usage"])

if __name__=="__main__":
    main()
