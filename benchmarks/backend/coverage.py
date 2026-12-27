"""Reconcile the local policy census with the frozen offline replay evidence."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import history, linear, phase2, ranking, value_trial
from benchmarks.backend.doudizhu import timing
from benchmarks.backend.inventory import PP, inventory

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
    policies = {r["id"]: r for r in census["policies"]}

    def verify_asset(path, digest):
        check(set(census["assets"][path]["pins"].values()) == {digest}, f"wrong model {path}")

    def load(name):
        data = (folder / name).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        report = json.loads(data)
        digest = report.get("library_sha256", "")
        check(
            isinstance(digest, str)
            and len(digest) == 64
            and set(digest) <= set("0123456789abcdef"),
            f"no native evidence in {name}",
        )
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

    def verify_games(trial, first, count):
        games = trial["games"]
        check(
            [g["seed"] for g in games] == list(range(first, first + count))
            and all(g["steps"] > 0 for g in games),
            "wrong deal block",
        )

    for name in ("arena.json", "history.json"):
        data = load(name)
        extra = name == "history.json"
        if extra:
            check(data["equivalence"] == "pass", name)
            check(
                [p["player"] for p in data["players"]] == ["pp45/" + k for k in history.CASES], name
            )
        for trial in data["players"]:
            key = trial["player"] if extra else players[trial["player"]]
            if extra:
                check(set(trial["assets"]) == set(policies[key]["assets"]), key)
                for path, digest in trial["assets"].items():
                    verify_asset(path, digest)
            verify_games(trial, 92005001, 4)
            hit = trial["native_batches"] > 0
            check(
                hit == (trial["integer_sums"] > 0) == (trial["cells"] > 0)
                and trial["coverage"] == ("partial" if hit else "unchanged"),
                key,
            )
            record(key, name, "shared_reduction" if hit else "unchanged")

    for name, expected in (("extra.json", ranking.ADDITIONAL), ("linear.json", linear.TRIALS)):
        data = load(name)
        check(
            data["equivalence"] == "pass"
            and [t["policy_id"] for t in data["trials"]] == list(expected),
            name,
        )
        for trial in data["trials"]:
            key = trial["policy_id"]
            check(trial["deals"] == 8 and trial["native_calls"] > 0, key)
            if name == "linear.json":
                (model,) = policies[key]["assets"]
                verify_asset(model, trial["model_sha256"])
                check(
                    trial["equivalence"] == "pass"
                    and trial["first_seed"] == linear.FIRST
                    and trial["native_calls"] == trial["original_calls"] == trial["raw_scores"]
                    and 0 < trial["hit_steps"] <= trial["steps"] - trial["forced_steps"],
                    key,
                )
                record(key, name, "linear_scores")
            else:
                scope = "bid_choice_only" if key.startswith("doudizhu/") else "integer_choice_only"
                check(
                    trial["scope"] == scope
                    and trial["first_seed"] == 92010001
                    and trial["native_calls"] <= trial["steps"],
                    key,
                )
                record(key, name, scope)

    name = "phase2.json"
    data = load(name)
    check(
        data["equivalence"] == "pass"
        and [t["id"] for t in data["trials"]]
        == ["pp45/phase2/" + config for config in phase2.CONFIGS],
        name,
    )
    for trial in data["trials"]:
        key = trial["id"]
        for path in policies[key]["assets"]:
            verify_asset(path, data["model_sha256"][path.removeprefix(PP)])
        verify_games(trial, phase2.FIRST, phase2.COUNT)
        calls = trial["calls"]
        scores = trial["verified_scores"]
        check(
            all(type(v) is int and v >= 0 for v in (*calls.values(), *scores.values()))
            and scores["behavior"] >= calls["behavior"]
            and scores["value"] >= calls["value"] + calls["discarded"],
            key,
        )
        hit = calls["value"] + calls["behavior"] > 0
        record(key, name, "phase2_scores" if hit else "unchanged")

    name = "value.json"
    confirm = load(name)
    check(
        confirm["library_sha256"] == data["library_sha256"] and confirm["equivalence"] == "pass",
        name,
    )
    for net in value_trial.NETWORKS:
        key = "pp45/phase2/" + net
        pairs = [t for t in confirm["trials"] if t["candidate"]["name"] == net]
        check([p["candidate"]["seed"] for p in pairs] == list(value_trial.SEEDS), key)
        for pair in pairs:
            for side in ("candidate", "original"):
                trial = pair[side]
                times = trial["timing"]["samples_ns"]
                check(
                    trial["deals"] == value_trial.DEALS
                    and len(times) == trial["steps"]
                    and all(t > 0 for t in times)
                    and timing(times) == trial["timing"],
                    key,
                )
                verify_asset(policies[key]["assets"][0], trial["model_sha256"])
            check(value_trial.evaluate_pair(pair["original"], pair["candidate"]) == pair, key)
        record(key, name, "phase2_scores")
        rows[key]["timing_gate"] = "pass" if all(p["verdict"] == "pass" for p in pairs) else "hold"
    check(len(confirm["trials"]) == len(value_trial.NETWORKS) * len(value_trial.SEEDS), name)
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
        "by_game": {
            game: dict(
                Counter(row["status"] for key, row in rows.items() if key.startswith(game + "/"))
            )
            for game in census["denominator"]["by_game"]
        },
        "total": len(rows),
        "production_replacements": 0,
        "policies": rows,
        "evidence_sha256": hashes,
    }


if __name__ == "__main__":
    print(json.dumps(summary(), sort_keys=True, indent=2))
