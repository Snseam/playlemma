"""Audit early experiments separately from the pre-registered comparison."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.doudizhu import paired, v7, v7_audit
from projects.doudizhu.rules import deal, settle, TRUMPS

DEV = v7_audit.HERE / "probes"


def probe(tag, start, n, compare_network=False):
    raw = gzip.decompress((DEV/f"{tag}.games.jsonl.gz").read_bytes())
    monitor = gzip.decompress((DEV/f"{tag}.monitor.jsonl.gz").read_bytes())
    rows = [json.loads(s) for s in raw.splitlines()]
    rival_names = ("ResNet", "PerfectDou", "FPDou-score", "FPDou-winrate")
    expected = [(seed, r) for seed in range(start, start+n) for r in rival_names]
    if [(r["seed"], r["rival"]) for r in rows] != expected:
        raise ValueError("wrong development schedule")
    counts, overrides = Counter(), Counter()
    opponents = defaultdict(list)
    for row in rows:
        seed = row["seed"]
        opponents[row["rival"]].append(row["pair"])
        for side, record in enumerate(row["pair"]):
            g = deal(seed)
            while g.landlord is None:
                g = g.step(int(g.turn == seed%3))
            policies = [v7.Policy() for _ in range(3)] if compare_network else None
            for i in record["actions"]:
                if int(g.turn != g.landlord) == side:
                    v = g.actor()
                    subset, reason = v7.lines(v)
                    counts[reason] += 1
                    if subset and i not in subset:
                        raise ValueError("violated tactical constraint")
                    if compare_network:
                        policy = policies[g.turn]
                        if policy.choose(v) != i:
                            raise ValueError(f"different V7 move on {seed} {row['rival']} {side}")
                        if policy.actor.overridden:
                            overrides[reason] += 1
                g = g.step(i)
            if (settle(g)["scores"] != record["scores"] or g.landlord != record["landlord"]
                    or sum(m.kind in TRUMPS for _, m in g.history) != record["bombs"]):
                raise ValueError("probe score mismatch")
    return dict(first=start, deals=n, monitoring=v7_audit.resources([json.loads(r) for r in monitor.splitlines()]),
                sha256=sha256(raw).hexdigest(), games=2*len(rows), policy_reasons=counts,
                overrides=overrides if compare_network else None,
                results={k: paired.summary(v) for k, v in opponents.items()})


def interruption():
    data = gzip.decompress((DEV/"halted01.games.jsonl.gz").read_bytes())
    monitor = gzip.decompress((DEV/"halted01.monitor.jsonl.gz").read_bytes())
    stopped = [json.loads(line) for line in data.splitlines()]
    first = gzip.decompress((v7_audit.DIR/"82000001.games.jsonl.gz").read_bytes())
    for row, other in zip(stopped, map(json.loads, first.splitlines()[:len(stopped)]), strict=True):
        for rec in row, other:
            for game in rec["pair"]:
                del game["time_ns"]
        if row != other:
            raise ValueError("inconsistent prefix after interruption")
    return dict(reason="Host free-memory floor of 8300 MiB on 16 workers", included_in_estimate=False,
                sha256=sha256(data).hexdigest(), pairs_matched=len(stopped), differences_excluding_time=0,
                monitoring=v7_audit.resources([json.loads(r) for r in monitor.splitlines()]))


if __name__ == "__main__":
    print(paired.dumps(dict(pilot=probe("pilot", 81001001, 2),
                            development=probe("dev01", 81002001, 64),
                            interrupted=interruption())))
