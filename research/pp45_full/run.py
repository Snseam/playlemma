"""Paired first-mover, conditional hand and lead-transfer experiments for PP45."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projects/pp45"))
from pp45.engine import DECK, PASS, State, deal, remove, show
from pp45.player import View
from v12 import deep, player

PLAN = json.loads((HERE / "protocol.json").read_text())


def scenarios():
    for model in ("pure", "deep"):
        for i in range(PLAN[model + "_deals"]):
            yield model, PLAN["first_seed"] + i, None
    for i in range(PLAN["hands"]):
        for j in range(PLAN["opponents_per_hand"]):
            yield "pure", PLAN["hand_seed"] + i, j


def initial(seed, draw):
    state = deal(seed)
    if draw is None:
        return state
    hand = state.hands[0]
    rng = Random(f"pp45:hand:{seed}:{draw}")
    other = tuple(sorted(rng.sample(remove(DECK, hand), 15)))
    return State((hand, other))


def rollout(s, actor, watch=False, steps=None):
    """Replay stored choices or run a policy. The player never receives the state."""
    moves = []
    split = None
    while s.winner is None:
        v = View.from_state(s)
        i = actor(v) if steps is None else steps[len(moves)]
        if not 0 <= i < len(v.actions):
            raise ValueError("Invalid action index")
        moves.append(i)
        s = s.play(v.actions[i])
        if watch and split is None and v.actions[i] == PASS and min(map(len, s.hands)) >= 2:
            split = (len(moves), s)
    return {"actions": moves, "winner": s.winner, "net0": s.scores[0]}, split


def run_one(key, saved=None):
    model, seed, draw = key
    actor = deep.choose if model == "deep" else player.choose
    s = initial(seed, draw)
    record = dict(model=model, seed=seed, draw=draw, hand=show(s.hands[0]), games=[])
    for first in (0, 1):
        watch = draw is None and model == "pure" and first == s.turn
        actions = saved["games"][first]["actions"] if saved is not None else None
        result, cut = rollout(replace(s, turn=first), actor, watch, actions)
        record["games"].append(result)
        if cut is not None:
            ply, node = cut
            # The transfer is a single intervention, never part of a standard game.
            assert node.target is None and node.history[-1][1] == PASS
            side = node.turn
            alt, _ = rollout(replace(node, turn=1-side), actor,
                             steps=saved["transfer"]["actions"] if saved is not None else None)
            record["transfer"] = dict(alt, ply=ply, side=side, first=first,
                                      own=len(node.hands[side]), other=len(node.hands[1-side]))
    if saved is not None and saved != record:
        raise ValueError(f"Replay mismatch at {key}")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write a new dataset to an empty directory")
    ap.add_argument("--rerun", action="store_true", help="Also recompute all policy decisions")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.out and args.rerun:
        ap.error("Choose either --out or --rerun")
    folder = args.out or HERE / "data"
    raw, summary = folder / "games.jsonl", folder / "summary.json"
    if args.out:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            ap.error("Output directory must be empty")
    keys = list(scenarios())
    if args.out or args.rerun:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_one, keys, chunksize=8))
        payload = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in rows).encode()
        if args.out:
            raw.write_bytes(payload)
        elif payload != raw.read_bytes():
            raise ValueError("New policy decisions differ from the archive")
    records = [run_one(k, json.loads(line)) for k, line in zip(keys, raw.read_bytes().splitlines(), strict=True)]
    result = summarize(records)
    result["hashes"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (raw, HERE/"protocol.json")}
    if args.out:
        summary.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    if result != json.loads(summary.read_text()):
        raise ValueError("Aggregate mismatch")
    print(f"PP45 paired starts: {2*len(records)} games, {result['lead']['all']['net_gain']['n']} interventions, {len(result['hands'])} fixed hands")


def estimate(values, binary=False):
    n = len(values)
    avg = fmean(values)
    z = 1.96
    if binary:
        center = (n*avg + z*z/2) / (n+z*z)
        d = z*sqrt(n*avg*(1-avg) + z*z/4) / (n+z*z)
    else:
        center = avg
        d = z * stdev(values) / sqrt(n) if n > 1 else None
    return {"n": n, "mean": round(avg, 6),
            "ci95": None if d is None else [round(center-d, 6), round(center+d, 6)]}


def describe(rows, binary):
    return {name: estimate([r[name] for r in rows], name in binary) for name in rows[0]}


def summarize(records):
    starts, hands, controls = (defaultdict(list) for _ in range(3))
    for row in records:
        a, b = row["games"]
        if row["draw"] is None:
            starts[row["model"]].append({
                "first_win": ((a["winner"] == 0) + (b["winner"] == 1))/2,
                "first_net": (a["net0"] - b["net0"])/2,
                "seat0_net_delta": a["net0"] - b["net0"],
                "starter_flips_winner": int(a["winner"] != b["winner"]),
            })
        else:
            hands[row["hand"]].append({
                "first_win": int(a["winner"] == 0), "second_win": int(b["winner"] == 0),
                "first_net": a["net0"], "second_net": b["net0"],
                "random_start_net": (a["net0"] + b["net0"])/2,
            })
        if "transfer" in row:
            alt = row["transfer"]
            keep = row["games"][alt["first"]]
            side = alt["side"]
            gain = (keep["net0"]-alt["net0"])*(1-2*side)
            values = dict(net_gain=gain, keep_worse=int(gain<0),
                          win_gain=int(keep["winner"] == side)-int(alt["winner"] == side))
            controls["all"].append(values)
            group = "2-5" if alt["own"] <= 5 else "6-10" if alt["own"] <= 10 else "11-15"
            controls[group].append(values)
    assert len(hands) == PLAN["hands"]
    return {name: {k: describe(v, binary) for k, v in data.items()}
            for name, data, binary in [("starter", starts, {"starter_flips_winner"}),
                                       ("lead", controls, {"keep_worse"}),
                                       ("hands", hands, {"first_win", "second_win"})]}


if __name__ == "__main__":
    main()
