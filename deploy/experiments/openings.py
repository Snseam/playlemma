"""Prepare and independently verify PP45 opening replies for pp45_gpu.py."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb, sqrt
from pathlib import Path
from random import Random
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects" / "pp45"))
from pp45.engine import DECK, RANKS, PASS, deal, legal, remove

SIZE = comb(30, 15)
KINDS = dict(single=1, pair=2, triple=3, straight=1, pairs=2, plane=3, bomb=4)


def query(seed):
    state = deal(seed)
    hand = state.hands[state.turn]
    stock = Counter(remove(DECK, hand))
    leads = defaultdict(dict)
    for m in state.actions():
        if m.kind in KINDS and len(m.cards) < 15:
            leads[m.kind][m.rank, len(m.cards)] = m
    rng = Random(seed ^ 417638)
    kind = rng.choice(sorted(leads))
    move = rng.choice(list(leads[kind].values()))
    n = len(move.cards)
    length = {"straight": n, "pairs": n//2, "plane": n//5}.get(kind, 1)
    row = dict(seed=seed, stock=[stock[r] for r in RANKS], kind=kind,
               copies=KINDS[kind], length=length, high=RANKS.index(move.rank))
    return row, move


def exact_cpu(row):
    # Count rank allocations, weighting each by the physical binomial multiplicity.
    # -1 is absorbing once a legal response has been seen. The second player's
    # hand consists of precisely the *other* 15 unseen cards.
    high, n, copies = row["high"], row["length"], row["copies"]
    dp = {(0, 0, 0): 1}
    left = 30
    for i, count in enumerate(row["stock"]):
        left -= count
        def advance(run, cards):
            if run == -1 or cards == 4 and (copies != 4 or i > high):
                return -1
            if cards < copies or n > 1 and i == 12:
                return 0
            if i > high and run+1 >= n:
                return -1
            return min(n-1, run+1)
        new = defaultdict(int)
        transitions = {(r, k): advance(r, k) for r in range(-1, n) for k in range(count+1)}
        weights = [comb(count, k) for k in range(count+1)]
        for (total, a, b), ways in dp.items():
            for k in range(max(0, 15-total-left), min(count, 15-total)+1):
                new[total+k, transitions[a, k], transitions[b, count-k]] += ways*weights[k]
        dp = new
    if sum(dp.values()) != SIZE:
        raise ValueError("Physical allocation count mismatch")
    return [sum(w for (_, a, _), w in dp.items() if a == -1), dp.get((15, -1, -1), 0)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder, count, start):
    if not 2 <= count <= 50000:
        raise ValueError("Expected 2 to 50000 independent deals")
    folder.mkdir(parents=True, exist_ok=False)
    worker = Path(__file__).with_name("pp45_gpu.py")
    (folder/worker.name).write_bytes(worker.read_bytes())
    rows = []
    seen = set()
    for seed in range(start, start+count):
        row, _ = query(seed)
        if row["kind"] not in seen or len(rows) < 8:
            row["expected"] = exact_cpu(row)
            seen.add(row["kind"])
        rows.append(row)
    jobs = folder / "jobs.json"
    jobs.write_text(json.dumps(rows, separators=(",", ":")))
    print("queries", len(rows), "Preflights", sorted(seen))
    print("jobs", sha(jobs), "worker", sha(worker))


def response(row, hand):
    counts = Counter(hand)
    run = 0
    for i, rank in enumerate(RANKS):
        if counts[rank] == 4 and (row["kind"] != "bomb" or i > row["high"]):
            return True
        run = run+1 if counts[rank] >= row["copies"] and (rank != 16 or row["length"] == 1) else 0
        if run >= row["length"] and i > row["high"]:
            return True
    return False


def referee(row, move, samples=8):
    rng = Random(row["seed"] ^ 5123764)
    pool = [r for n, r in zip(row["stock"], RANKS) for _ in range(n)]
    for _ in range(samples):
        rng.shuffle(pool)
        for h in (pool[:15], pool[15:]):
            hand = tuple(sorted(h))
            reply = legal(hand, 15-len(move.cards), move) != (PASS,)
            if reply != response(row, hand):
                raise ValueError(f"Referee mismatch at {row['seed']}")


def summarize(counts):
    # For m even samples, V_iid=p(1-p)/m; V_pair=(p(1-p)+q-p*p)/m.
    iid = [a*(SIZE-a) for a, _ in counts]
    cov = [both*SIZE-a*a for a, both in counts]
    return dict(n=len(counts), nonconstant=sum(x > 0 for x in iid),
                better=sum(x < 0 for x in cov), worse=sum(x > 0 for x in cov),
                iid_rmse72=sqrt(fmean(iid)/72)/SIZE,
                paired_rmse72=sqrt((fmean(iid)+fmean(cov))/72)/SIZE,
                variance_reduction=-sum(cov)/sum(iid) if sum(iid) else None)


def verify(folder, start, count, limit=None):
    jobs = folder / "jobs.json"
    path = folder / "counts.jsonl"
    worker = Path(__file__).with_name("pp45_gpu.py")
    if sha(worker) != sha(folder / worker.name):
        raise ValueError("Worker changed")
    digest = sha(jobs)
    rows = json.loads(jobs.read_bytes())
    results = path.read_bytes().splitlines()
    if len(rows) != count or len(results) != count:
        raise ValueError("Incomplete or extra rows")
    groups = defaultdict(list)
    referee_checks = 0
    for i, line in enumerate(results):
        if limit and i >= limit:
            break
        row, move = query(start+i)
        if "expected" in rows[i]:
            row["expected"] = exact_cpu(row)
        tag, index, a, both = json.loads(line)
        if (tag, index, row) != (digest, i, rows[i]) or [a, both] != exact_cpu(row):
            raise ValueError(f"Bad receipt at {i}")
        if i % 64 == 0 or "expected" in row:
            referee(row, move)
            referee_checks += 16
        groups["total"].append((a, both))
        groups[row["kind"]].append((a, both))
    return dict(start=start, deals=len(groups["total"]), worlds_per_query=SIZE, referee_checks=referee_checks,
                jobs=digest, worker=sha(worker), counts=sha(path),
                stats={k:summarize(v) for k,v in sorted(groups.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["prepare", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if args.op == "prepare":
        prepare(args.folder, args.count, args.start)
    else:
        print(json.dumps(verify(args.folder, args.start, args.count), indent=2))
