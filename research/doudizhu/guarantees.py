"""Cross-check the pooled proof against a separate solver with explicit hidden deals."""
import argparse
import json
from pathlib import Path

from engines.doudizhu import proof, worlds
from projects.doudizhu.rules import deal

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "benchmarks/doudizhu/acceptance.jsonl"


def prove(v):
    expected = worlds.prove(v)
    certificate = proof.solve(v, None)
    if not certificate.complete or list(certificate.values) != [m["guarantee"] for m in expected["actions"]]:
        raise ValueError("aggregate and explicit world proofs disagree")
    return expected


def corpus():
    # Retain just the first nontrivial <=8-card decision per seed. Old match data only.
    used = set()
    with SOURCE.open() as stream:
        for line in stream:
            row = json.loads(line)
            seed = row["seed"]
            if seed in used:
                continue
            s = deal(seed)
            for step, i in enumerate(row["arms"]["v2"]["moves"]):
                if (sum(map(len, s.hands)) <= 8 and len(s.actions()) > 1
                        and all(len(m.cards) < len(s.hands[s.turn]) for m in s.actions())):
                    used.add(seed)
                    yield dict(seed=seed, rotation=row["seat"], step=step, **prove(s.actor()))
                    break
                s = s.step(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    save = parser.parse_args().write
    rows = list(corpus())
    body = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path = HERE / "guarantees.jsonl"
    if save:
        path.write_text(body)
    elif body != path.read_text():
        raise ValueError("different local results")
    for role in ("landlord", "farmer"):
        subset = [r for r in rows if r["role"] == role]
        print(role, "positions", len(subset), "root actions", sum(len(r["actions"]) for r in subset),
              "worlds", sum(r["worlds"] for r in subset), "guaranteed", sum(r["guaranteed"] for r in subset),
              "tight bounds", sum(r["closed"] for r in subset),
              "partial and tight", sum(r["closed"] and r["lower"] not in ("0", "1") for r in subset))


if __name__ == "__main__":
    main()
