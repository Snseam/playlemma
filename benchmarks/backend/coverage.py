"""Reconcile the local policy census with the frozen offline replay evidence."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.backend.inventory import inventory

RESULTS = Path(__file__).with_name("results")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def summary(folder=RESULTS):
    census = inventory()
    check(not census["registry_gaps"], "unmapped registry entries")
    rows = {p["id"]: {"status": "untested", "evidence": []} for p in census["policies"]}
    players = census["registries"]["arena/pp45_match.py:PLAYERS"]
    hashes = {}

    def load(name):
        data = (folder / name).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        report = json.loads(data)
        check(report.get("library_sha256"), f"no native evidence in {name}")
        return report

    def record(key, name, status):
        row = rows[key]
        check(row["status"] in ("untested", status), f"conflict for {key}")
        row["status"] = status
        row["evidence"].append(name)

    for version in ("v4", "v4.1"):
        for seed in (92001001, 92002001, 92003001):
            name = f"ddz-{version}-{seed}.json"
            d = load(name)
            check(
                d["backend"] == "chalkstub"
                and d["version"] == version
                and d["first_seed"] == seed
                and d["model_calls"] > 0
                and d["fallbacks"] == 0
                and d["deals"] == 16
                and d["verdict"] == "pass"
                and all(d["limits"].values()),
                name,
            )
            if seed == 92003001:
                check(
                    d["paired"]
                    and len(d["games"]) == 32
                    and d["paired_outcomes"]["team_net"] == 0
                    and d["paired_outcomes"]["win_credit"] == 0.5,
                    name,
                )
            record(f"doudizhu/{version}/v2-bid", name, "compact_replay")

    for suffix in ("default", "uniform"):
        name = f"ranking-{suffix}.json"
        data = load(name)
        check(data["equivalence"] == "pass" and len(data["trials"]) == 5, name)
        for trial in data["trials"]:
            game, profile = trial["game"], trial["profile"]
            if profile in ("v2", "v2-pass"):
                key = f"doudizhu/{profile}/native"
            else:
                key = census["registries"][f"adapters/{game}.py:profiles"][profile]
            check(0 < trial["native_calls"] <= trial["steps"], name)
            record(key, name, "integer_choice_only")
        name = f"guandan-{suffix}.json"
        gd = load(name)
        check(gd["equivalence"] == "pass" and gd["timed_d0_calls"] > 0, name)
        for goal in ("net", "win"):
            check(any(r["case"].endswith("/" + goal) for r in gd["sample_cases"]), name)
            record(f"guandan/v4/{goal}", name, "sample_reduction")
        name = f"pp45-{suffix}.json"
        pp = load(name)
        check(
            pp["posterior_control"]["bypassed"]
            and pp["reports"] == 48
            and pp["d0_requests"] == 2 * pp["timed_reports_per_path"],
            name,
        )
        for goal in ("win", "net", "balanced"):
            check(goal in pp["by_objective"], name)
            record(players[goal], name, "opening_reduction")
    for trial in load("arena.json")["players"]:
        hit = trial["native_batches"] > 0
        check(hit == (trial["integer_sums"] > 0) and len(trial["games"]) == 4, "arena mismatch")
        record(players[trial["player"]], "arena.json", "shared_reduction" if hit else "unchanged")
    services = {
        key
        for registry, values in census["registries"].items()
        if registry.startswith("adapters/")
        for key in values.values()
    }
    check(
        len(services) == 9 and all(rows[k]["evidence"] for k in services | set(players.values())),
        "incomplete service or arena coverage",
    )
    for key, row in rows.items():
        check(len(row["evidence"]) == len(set(row["evidence"])), f"duplicate evidence for {key}")
    counts = Counter(r["status"] for r in rows.values())
    return {
        "counts": dict(counts),
        "total": len(rows),
        "production_replacements": 0,
        "policies": rows,
        "evidence_sha256": hashes,
    }


if __name__ == "__main__":
    print(json.dumps(summary(), sort_keys=True, indent=2))
