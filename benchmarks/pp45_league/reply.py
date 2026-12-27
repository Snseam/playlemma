"""Paired-vs-IID variance of the DIFFERENCE of two legal-reply events, on E7 leads."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"projects/pp45"), str(ROOT)]
from compact.nine import finish
from compact.policy import Player
from pp45.engine import RANKS, DECK, legal, PASS, remove, deal
from pp45.player import View
from research.pp45_league.opening import weight, OPEN, WIDTH, PILOT

SIZE = comb(30, 15)
COPIES = dict(single=1, pair=2, triple=3, straight=1, pairs=2, plane=3, bomb=4, four=4)


def shape(m):
    length = len(m.cards)//{"straight": 1, "pairs": 2, "plane": 5}[m.kind] if m.kind in (
        "straight", "pairs", "plane") else 1
    # Any four-of-a-kind can respond as a bomb to four-with-three.
    return [COPIES[m.kind], length, -1 if m.kind == "four" else RANKS.index(m.rank)]


def queries(start, count):
    root = Player(weight("root", "sha256"))
    for seed in range(start, start+10*count):
        v = View.from_state(deal(seed))
        if len(v.actions) < WIDTH or finish(v, True) is not None:
            continue
        q = root.infer(v, (), 0)[0]
        ids = sorted(range(len(q)), key=lambda i: -q[i])[:WIDTH]
        if q[ids[5]] < q[ids[0]] - OPEN["cut"]:
            continue
        a = v.actions[ids[0]]
        b = next((v.actions[i] for i in ids[6:] if shape(v.actions[i]) != shape(a)), None)
        if b is None:
            continue
        stock = Counter(remove(DECK, v.hand))
        yield dict(seed=seed, stock=[stock[r] for r in RANKS], a=shape(a), b=shape(b)), a, b
        count -= 1
        if not count:
            return
    raise ValueError("Insufficient distinct reply families")


def step(state, spec, r, k):
    copies, length, high = spec
    if state == -1 or k == 4 and (copies != 4 or r > high):
        return -1
    if k < copies or length > 1 and r == 12:
        return 0
    return -1 if r > high and state+1 >= length else min(length-1, state+1)


def joint(stock, a, b, complement):
    # Rank automata for A(H), B(H) or B(stock-H), weighted by physical multiplicity.
    dp = {(0, 0, 0): 1}
    left = sum(stock)
    for r, copies in enumerate(stock):
        left -= copies
        nxt = defaultdict(int)
        for (n, x, y), mass in dp.items():
            for k in range(max(0, 15-left-n), min(copies, 15-n)+1):
                xx = step(x, a, r, k)
                yy = step(y, b, r, copies-k if complement else k)
                nxt[n+k, xx, yy] += mass * comb(copies, k)
        dp = nxt
    if sum(dp.values()) != SIZE:
        raise ValueError("Wrong allocation mass")
    return [sum(v for (_, x, _), v in dp.items() if x == -1),
            sum(v for (_, _, y), v in dp.items() if y == -1), dp.get((15, -1, -1), 0)]


def moments(row):
    stock, a, b = row["stock"], row["a"], row["b"]
    pa, pb, ab = joint(stock, a, b, False)
    aa_c = joint(stock, a, a, True)[2]
    bb_c = joint(stock, b, b, True)[2]
    ab_c = joint(stock, a, b, True)[2]
    mean = (pa-pb)/SIZE
    var = (pa+pb-2*ab)/SIZE - mean**2
    cov = (aa_c+bb_c-2*ab_c)/SIZE - mean**2
    return mean, var/PILOT, (var+cov)/PILOT


def referee(row, moves):
    rng = Random(row["seed"] ^ 372119)
    pool = [r for r, n in zip(RANKS, row["stock"]) for _ in range(n)]
    for _ in range(8):
        rng.shuffle(pool)
        for hand in (pool[:15], pool[15:]):
            for spec, m in zip((row["a"], row["b"]), moves, strict=True):
                state = 0
                for i, r in enumerate(RANKS):
                    state = step(state, spec, i, hand.count(r))
                if (state == -1) != (legal(tuple(sorted(hand)), 15-len(m.cards), m) != (PASS,)):
                    raise ValueError("Legal reply mismatch")


def worker():
    # Reuse fleet's existing Windows guard, timeout, draw stream and receipts unchanged.
    source = (ROOT/"deploy/experiments/sampler.cjs").read_text()
    edits = [
        ("function hit(other) {", "function responds(other, [copies, length, high]) {"),
        ("let x = 0, xx = 0, y = 0, yy = 0;", """
  function hit(other) { return responds(other, row.a) - responds(other, row.b); }
  let x = 0, xx = 0, y = 0, yy = 0;"""),
        ("t < 72;", f"t < {PILOT};"), ("t < 36)", f"t < {PILOT//2})"),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Check the fleet sampler version")
        source = source.replace(old, new)
    return source.encode()


def digest(raw):
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    cases = list(queries(args.start, args.count))
    raw = json.dumps([r for r, _, _ in cases], separators=(",", ":")).encode()
    folder = args.folder
    jobs, code = folder/"jobs.json", folder/"reply.cjs"
    if args.action == "prepare":
        folder.mkdir(parents=True, exist_ok=False)
        jobs.write_bytes(raw)
        code.write_bytes(worker())
        print("queries", len(cases), "last_seed", cases[-1][0]["seed"],
              "jobs", digest(raw), "worker", digest(code.read_bytes()))
        return
    receipt = json.loads((folder/"receipt.json").read_text())
    result = (folder/"sample.json").read_bytes()
    if (jobs.read_bytes() != raw or code.read_bytes() != worker() or
        [receipt[k] for k in ("digest", "file", "result", "count")] !=
            [digest(raw), digest(worker()), digest(result), len(cases)]):
        raise ValueError("Receipt mismatch")
    rep = receipt["repetitions"]
    loss = [0., 0., 0., 0.]
    checks = 0
    for i, ((row, a, b), (x, xx, y, yy)) in enumerate(zip(cases, json.loads(result), strict=True)):
        if i < 8 or i % 32 == 0:
            referee(row, (a, b))
            checks += 32
        mean, iid, paired = moments(row)
        for j, (s, ss) in enumerate(((x, xx), (y, yy))):
            if not (s*s <= ss*rep <= (PILOT*rep)**2):
                raise ValueError("Invalid moments")
            loss[j] += ss/(PILOT**2*rep) - 2*mean*s/(PILOT*rep) + mean**2
        loss[2] += iid
        loss[3] += paired
    print(json.dumps(dict(queries=len(cases), reply_checks=checks, repetitions=rep,
          empirical_rmse=[sqrt(v/len(cases)) for v in loss[:2]],
          exact_rmse=[sqrt(v/len(cases)) for v in loss[2:]], receipt=receipt), indent=2))


if __name__ == "__main__":
    main()
