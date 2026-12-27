"""Standard-library independent verification from raw terminal outcomes.

The two-sided exact sign test is diagnostic only. It does not affect registration.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import comb, sqrt

from benchmarks.doudizhu import v7_lock

ROOT = v7_lock.LOCK.parent


def estimate(values):
    n = len(values)
    s = sum(values)
    # values contain twice the per-deal outcome (win count or signed score sum).
    mean = s / (2*n)
    half = .98 * sqrt((n*sum(x*x for x in values) - s*s)/(n*n*(n-1)))
    return {"mean": round(mean, 7), "ci95": [round(mean-half, 7), round(mean+half, 7)]}


def verify():
    v7_lock.verify()
    report = json.loads((ROOT/"report.json").read_text())
    rows, wins, points = set(), defaultdict(list), defaultdict(list)
    for batch in report["batches"]:
        log = ROOT/"batches"/f"{batch['first']}.games.jsonl.gz"
        raw = gzip.decompress(log.read_bytes())
        if sha256(raw).hexdigest() != batch["games_sha256"]:
            raise ValueError("changed raw records")
        for row in map(json.loads, raw.splitlines()):
            seed, name = row["seed"], row["rival"]
            if (seed, name) in rows or not v7_lock.FIRST <= seed < v7_lock.FIRST + v7_lock.SCHEDULE[name]:
                raise ValueError("duplicate or wrong seed")
            rows.add((seed, name))
            g, h = row["pair"]
            landlord = seed % 3
            if g["landlord"] != landlord or h["landlord"] != landlord:
                raise ValueError("role drift")
            a = g["scores"][landlord]
            b = sum(s for i, s in enumerate(h["scores"]) if i != landlord)
            wins[name].append((a > 0) + (b > 0))
            points[name].append(a+b)
    if {k: len(v) for k, v in wins.items()} != v7_lock.SCHEDULE or 2*len(rows) != report["games"]:
        raise ValueError("missing sample")
    diagnostics = {}
    for name in v7_lock.SCHEDULE:
        r = report["results"][name]
        wp, net = estimate(wins[name]), estimate(points[name])
        if wp != r["win_credit"] or net != r["team_net"]:
            raise ValueError("incorrect confidence bounds")
        if r["passed"] != (wp["ci95"][0] > .5 and net["ci95"][0] > 0):
            raise ValueError("incorrect threshold")
        c = Counter(wins[name])
        n = c[0]+c[2]
        # Condition on a decisive pair (both games won or both lost).
        tail = sum(comb(n, k) for k in range(min(c[0], c[2])+1))
        p = min(1., float(Fraction(2*tail, 1 << n)))
        diagnostics[name] = dict(double_win=c[2], split=c[1], double_loss=c[0],
                                 exact_two_sided_sign_p=p)
    if report["all_passed"] != all(g["passed"] for g in report["results"].values()):
        raise ValueError("incorrect joint decision")
    return diagnostics


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
