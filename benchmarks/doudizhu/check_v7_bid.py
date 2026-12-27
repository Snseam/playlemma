"""Compare auction and play separately against the archived bid123 reference moves."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from benchmarks.doudizhu.v7_bid import BidActor
from projects.doudizhu.rules import deal


def check(path):
    data = path.read_bytes()
    counts = Counter()
    for line in data.splitlines():
        row = json.loads(line)
        for rec in row["games"]:
            g = deal(row["seed"])
            actors = [BidActor() for _ in range(3)]
            for i in rec["actions"]:
                if g.turn != rec["hero"]:
                    stage = "auction" if g.landlord is None else "play"
                    j = actors[g.turn].choose(g.actor())
                    counts[stage] += 1
                    counts[stage+"_diff"] += i != j
                    if i != j:
                        print("mismatch", row["seed"], g.turn, len(g.history), i, j, file=sys.stderr)
                g = g.step(i)
            if g.turn is not None:
                raise ValueError("incomplete trace")
            counts["games"] += 1
            counts["draws"] += g.landlord is None
    return dict(sha256=sha256(data).hexdigest(), results=counts)


if __name__ == "__main__":
    p = Path(__file__).with_name("v7_evidence")/"auction_reference.jsonl"
    report = check(p)
    print(json.dumps(report, indent=2))
    if report["results"]["auction_diff"] or report["results"]["play_diff"]:
        raise SystemExit("different decisions")
