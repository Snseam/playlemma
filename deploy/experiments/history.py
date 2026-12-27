"""Forced-pass histories for PP45. Prepare public views and verify Node against rank DP."""
import argparse
from collections import Counter, defaultdict
import json
from math import comb, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from openings import DECK, KINDS, PASS, RANKS, SIZE, deal, legal, remove, response, sha
from pp45.belief import sample_hands

WORKER = Path(__file__).with_suffix(".cjs")
METHODS = ("ignore", "reject", "snis", "conditional", "stratified")
BUDGET = 72


def cases(start, count):
    """One opening per deal, retaining only genuinely forced passes."""
    if not 1 <= count <= 16384:
        raise ValueError("Invalid count")
    policy = Random(972451 + start)
    streams = Random(814108 + start)
    kept = 0
    for seed in range(start, start + 100 * count):
        state = deal(seed)
        family = policy.choice(("single", "pair"))
        leads = [m for m in state.actions() if m.kind == family]
        if not leads:
            continue
        first = policy.choice(leads[-3:])
        after = state.play(first)
        if after.actions() != (PASS,):
            continue
        view = after.play(PASS)
        hand = view.hands[view.turn]
        targets = defaultdict(dict)
        for move in view.actions():
            if move.kind in KINDS and move.kind != "bomb" and len(move.cards) < len(hand):
                targets[move.kind][move.rank, len(move.cards)] = move
        kind = policy.choice(sorted(targets))
        target = policy.choice(list(targets[kind].values()))
        n = len(target.cards)
        length = {"straight": n, "pairs": n//2, "plane": n//5}.get(kind, 1)
        unseen = Counter(remove(DECK, hand + first.cards))
        row = dict(stream=streams.getrandbits(32), stock=[unseen[r] for r in RANKS],
                   passCopies=len(first.cards), passHigh=RANKS.index(first.rank),
                   copies=KINDS[kind], high=RANKS.index(target.rank), length=length)
        yield row, (seed, hand, view.history, view.turn, target)
        kept += 1
        if kept == count:
            return
    raise ValueError("Insufficient forced passes")


def exact(row):
    """Forward automaton, independent of the Node subset index decoder.

    The pass excludes all bombs. Run -1 absorbs a successful reply.
    """
    dp = {(0, 0): 1}
    for r, n in enumerate(row["stock"]):
        cap = min(n, row["passCopies"]-1 if r > row["passHigh"] else 3)
        transitions = defaultdict(int)
        for (used, run), ways in dp.items():
            for k in range(min(15-used, cap)+1):
                next_run = run
                if run >= 0:
                    ok = k >= row["copies"] and (row["length"] == 1 or r < 12)
                    next_run = min(row["length"], run+1) if ok else 0
                    if next_run == row["length"] and r > row["high"]:
                        next_run = -1
                transitions[used+k, next_run] += ways*comb(n, k)
        dp = transitions
    total = sum(w for (n, _), w in dp.items() if n == 15)
    if not 0 < total <= SIZE:
        raise ValueError("Impossible forced pass")
    return total, dp.get((15, -1), 0)


def reference(row, context):
    _, hand, history, seat, move = context
    first = history[0][1]
    samples = sample_hands(hand, 15, history, seat, BUDGET)
    if len(samples) != BUDGET:
        raise ValueError("Missing conditional hands")
    hits = 0
    for cards in samples:
        if legal(cards, len(hand), first) != (PASS,):
            raise ValueError("Invalid historical pass")
        reply = legal(cards, len(hand)-len(move.cards), move) != (PASS,)
        if reply != response(dict(row, kind=move.kind), cards):
            raise ValueError("Reply disagrees with referee")
        hits += reply
    return hits / BUDGET


def prepare(folder, start, count):
    folder.mkdir(exist_ok=False, parents=True)
    (folder/WORKER.name).write_bytes(WORKER.read_bytes())
    rows = [row for row, _ in cases(start, count)]
    path = folder/"jobs.json"
    path.write_text(json.dumps(rows, separators=(",", ":")))
    return {"digest": sha(path), "file": sha(WORKER), "count": count}


def summary(records):
    risk = {name: sqrt(max(0, fmean(rec["mse"][name] for rec in records))) for name in METHODS}
    paired = [rec["mse"]["stratified"] - rec["mse"]["conditional"] for rec in records]
    delta = fmean(paired)
    radius = 1.96 * stdev(paired)/sqrt(len(paired)) if len(paired) > 1 else None
    return dict(count=len(records), rmse=risk,
                conditional_rmse_theory=sqrt(fmean(rec["variance"] for rec in records)),
                nonconstant=sum(rec["variance"] > 0 for rec in records),
                reject_keep=fmean(rec["keep"] for rec in records),
                reject_keep_theory=fmean(rec["acceptance"] for rec in records),
                reject_empty=fmean(rec["empty"] for rec in records),
                snis_ess=fmean(rec["ess"] for rec in records),
                snis_signed_bias=fmean(rec["bias"] for rec in records),
                paired_mse_delta=delta,
                paired_mse_ci95=[delta-radius, delta+radius] if radius is not None else None)


def verify(folder, start, count, repetitions, stride=16):
    if stride < 1 or not 1 <= repetitions <= 1024:
        raise ValueError("Invalid verification settings")
    meta = json.loads((folder/"receipt.json").read_bytes())
    jobs, sample = folder/"jobs.json", folder/"sample.json"
    if (meta["digest"] != sha(jobs) or meta["result"] != sha(sample)
            or meta["count"] != count or meta["repetitions"] != repetitions
            or meta["file"] != sha(WORKER) or meta["file"] != sha(folder/WORKER.name)):
        raise ValueError("Receipt mismatch")
    rows, values = json.loads(jobs.read_bytes()), json.loads(sample.read_bytes())
    groups = defaultdict(list)
    referee_mse = []
    last = None
    for i, ((row, context), stored, value) in enumerate(zip(cases(start, count), rows, values, strict=True)):
        if stored != row:
            raise ValueError(f"View mismatch at {i}")
        last, _, _, _, target = context
        size, kept, empty, ess, moments = value
        total, hits = exact(row)
        p = hits/total
        if (size != total or not 0 <= empty <= repetitions or
                not repetitions-empty <= kept <= BUDGET*(repetitions-empty) or
                not 1-1e-6 <= ess/repetitions <= BUDGET+1e-6):
            raise ValueError(f"Invalid sample counts at {i}")
        if i % stride == 0:
            referee_mse.append((reference(row, context)-p)**2)
        mse = {}
        for key, (x, xx) in zip(METHODS, moments, strict=True):
            if not (isfinite(x) and isfinite(xx) and 0 <= x <= repetitions+1e-7
                    and x*x/repetitions-1e-7 <= xx <= x+1e-7):
                raise ValueError(f"Bad moments at {i}")
            mse[key] = max(0, (xx-2*x*p)/repetitions+p*p)
        if hits in (0, total) and max(mse[k] for k in METHODS[2:]) > 1e-10:
            raise ValueError(f"Constant query failed at {i}")
        record = dict(variance=p*(1-p)/BUDGET, mse=mse,
                      keep=kept/(BUDGET*repetitions), acceptance=total/SIZE,
                      empty=empty/repetitions, ess=ess/repetitions, bias=moments[2][0]/repetitions-p)
        groups["total"].append(record)
        groups[target.kind].append(record)
        groups["pass_single" if row["passCopies"] == 1 else "pass_pair"].append(record)
    return dict(meta, start=start, last=last, budget=BUDGET, referee_checks=2*BUDGET*len(referee_mse),
                belief_views=len(referee_mse), belief_rmse=sqrt(fmean(referee_mse)),
                stats={k:summary(v) for k, v in sorted(groups.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "verify"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--repetitions", type=int)
    args = parser.parse_args()
    if args.op == "prepare":
        result = prepare(args.folder, args.start, args.count)
    else:
        if args.repetitions is None:
            parser.error("verify requires --repetitions")
        result = verify(args.folder, args.start, args.count, args.repetitions)
    print(json.dumps(result, indent=2))
