"""Reconcile the local policy census with the frozen offline replay evidence."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import (
    choices,
    compact,
    continuation,
    gd_policy,
    history,
    initiative,
    initiative_trial,
    linear,
    phase2,
    ranking,
    student,
    value_trial,
)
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
        check(
            set(census["assets"][path]["pins"].values()) == {digest},
            f"wrong model {path}",
        )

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
            f"wrong deal block for {trial.get('id', trial.get('player'))}",
        )

    for name in ("arena.json", "history.json"):
        data = load(name)
        extra = name == "history.json"
        if extra:
            check(data["equivalence"] == "pass", name)
            check(
                [p["player"] for p in data["players"]] == ["pp45/" + k for k in history.CASES],
                name,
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

    for name, expected in (
        ("extra.json", ranking.ADDITIONAL),
        ("linear.json", linear.TRIALS),
    ):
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

    name = "compact.json"
    data = load(name)
    check(
        data["schema"] == "playlemma.pp45-compact/v1"
        and data["equivalence"] == "pass"
        and [p["player"] for p in data["players"]] == ["pp45/" + c for c in compact.CASES]
        and len(data["player_sha256"]) == 64,
        name,
    )
    for case, trial in zip(compact.CASES, data["players"], strict=True):
        key = "pp45/" + case
        check(
            trial["assets"] == {compact.ASSET: compact.MODEL_SHA256}
            and trial["library_sha256"] == data["library_sha256"]
            and trial["player_sha256"] == data["player_sha256"],
            key,
        )
        verify_asset(compact.ASSET, compact.MODEL_SHA256)
        verify_games(trial, compact.FIRST, compact.COUNT)
        steps = sum(game["steps"] for game in trial["games"])
        batches, means, cells = (trial[k] for k in ("native_batches", "verified_means", "cells"))
        hit = compact.CASES[case] > 0
        check(
            all(type(n) is int for n in (batches, means, cells, trial["infer_calls"]))
            and 0 < trial["infer_calls"] <= steps
            and 0 <= batches <= trial["infer_calls"]
            and (
                0 < 2 * batches <= means <= 10 * batches and means % 2 == 0 and cells >= means
                if hit
                else batches == means == cells == 0
            )
            and trial["coverage"] == ("partial" if hit else "unchanged")
            and all(
                len(trial["timing_ns"][k]) == steps and all(t > 0 for t in trial["timing_ns"][k])
                for k in ("original", "candidate")
            ),
            key,
        )
        record(key, name, "compact_means" if hit else "unchanged")

    name = "initiative.json"
    data = load(name)
    check(
        data["schema"] == "playlemma.initiative/v1"
        and data["equivalence"] == "pass"
        and [t["id"] for t in data["trials"]] == ["guandan/v7/" + x for x in initiative.CASES]
        and data["model_sha256"] == initiative.PIN
        and 0 < data["elapsed_ns"] <= initiative.BUDGET_NS,
        name,
    )
    verify_asset(initiative.MODEL, initiative.PIN)
    for trial, repeat in zip(data["trials"], data["repeat"], strict=True):
        check(
            trial["id"] == repeat["id"]
            and trial["games"] == repeat["games"]
            and trial["reversed"] is False
            and repeat["reversed"] is True,
            trial["id"],
        )
    for trial in data["trials"] + data["repeat"]:
        key = trial["id"]
        verify_games(trial, initiative.FIRST, initiative.COUNT)
        games = trial["games"]
        calls = sum(g["calls"] for g in games)
        check(
            trial["decision"] == "retain_original"
            and calls == trial["native_calls"]
            and all(
                g["level"] == i + 2
                and 0 <= g["calls"] <= g["steps"]
                and len(g["trace_sha256"]) == 64
                and sorted(g["order"]) == list(range(4))
                and sum(g["scores"]) == 0
                for i, g in enumerate(games)
            ),
            key,
        )
        for field, count in (
            ("steps", sum(g["steps"] for g in games)),
            ("predictions", calls),
        ):
            for side in ("original", "candidate"):
                stats = trial[field][side]
                if not count:
                    check(stats is None, key)
                    continue
                values = stats["samples_ns"]
                check(
                    len(values) == count and all(t > 0 for t in values) and timing(values) == stats,
                    key,
                )
        if not trial["reversed"]:
            record(key, name, "tree_scores" if calls else "unchanged")

    name = "initiative-trial.json"
    confirm = load(name)
    check(
        confirm["schema"] == "playlemma.initiative-trial/v1"
        and confirm["library_sha256"] == data["library_sha256"]
        and confirm["equivalence"] == "pass",
        name,
    )
    expected = [(case, seed) for case in initiative.CASES for seed in initiative_trial.SEEDS]
    check(len(confirm["trials"]) == len(expected), name)
    for (case, seed), pair in zip(expected, confirm["trials"], strict=True):
        key = "guandan/v7/" + case
        check(
            pair["original"]["id"] == key
            and pair["original"]["seed"] == seed
            and rows[key]["status"] == "tree_scores"
            and initiative_trial.evaluate_pair(
                pair["original"], pair["candidate"], confirm["library_sha256"]
            )
            == pair,
            key,
        )
        if seed == initiative_trial.SEEDS[0]:
            record(key, name, "tree_scores")
            rows[key]["timing_gate"] = "pass"
        if pair["verdict"] != "pass":
            rows[key]["timing_gate"] = "hold"

    def digest_ok(value):
        return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")

    def verify_replay(trial, key, module):
        verify_games(trial, module.FIRST, module.COUNT)
        check(not policies[key]["external"], key)
        check(set(trial.get("assets", {})) == set(policies[key]["assets"]), key)
        for path, digest in trial.get("assets", {}).items():
            verify_asset(path, digest)
        seats = {"pp45": 2, "guandan": 4, "doudizhu": 3}[key.split("/")[0]]
        for g in trial["games"]:
            check(
                type(g["steps"]) is int
                and len(g["scores"]) == seats
                and sum(g["scores"]) == 0
                and digest_ok(g["trace_sha256"]),
                key,
            )
            if seats == 2 and module is not choices:
                check(g["winner"] in (0, 1) and g["scores"][g["winner"]] > 0, key)
        steps = sum(g["steps"] for g in trial["games"])
        for side in ("original", "candidate"):
            values = trial[side]["samples_ns"] if module is choices else trial["timing_ns"][side]
            check(
                len(values) == steps and all(type(t) is int and t > 0 for t in values),
                key,
            )
            if module is choices:
                check(timing(values) == trial[side], key)
            if module is continuation:
                stats = timing(values)
                stats.pop("samples_ns")
                check(stats == trial["summary_ns"][side], key)
        return steps

    name = "choices.json"
    data = load(name)
    cpu_digest = data["library_sha256"]
    check(
        data["schema"] == "playlemma.choices/v1"
        and data["equivalence"] == "pass"
        and [t["id"] for t in data["trials"]] == list(choices.CASES)
        and 0 < data["elapsed_ns"] <= 180_000_000_000,
        name,
    )
    for trial in data["trials"]:
        key = trial["id"]
        steps = verify_replay(trial, key, choices)
        check(
            all(type(trial[k]) is int for k in ("native_calls", "keys", "ties"))
            and 0 < trial["native_calls"] <= steps
            and trial["keys"] >= 2 * trial["native_calls"]
            and 0 <= trial["ties"] <= trial["native_calls"],
            key,
        )
        record(key, name, "order_only")

    for group, module in (("student", student), ("continuation", continuation)):
        name = group + ".json"
        data = load(name)
        check(
            data["schema"] == f"playlemma.pp45-{group}/v1"
            and data["equivalence"] == "pass"
            and data["library_sha256"] == cpu_digest
            and 0 < data["elapsed_ns"] <= 180_000_000_000
            and [t["player"] for t in data["players"]] == ["pp45/" + x for x in module.CASES],
            name,
        )
        fields = ("student_sha256", "posterior_sha256") if module is student else ("quick_sha256",)
        for trial in data["players"]:
            key = trial["player"]
            steps = verify_replay(trial, key, module)
            for field in ("library_sha256", *fields):
                check(trial[field] == data[field] and digest_ok(data[field]), key)
            batches = trial["native_batches"]
            if module is student:
                reductions, calls = trial["verified_means"], trial["infer_calls"]
                posterior = trial["posterior_calls"]
                check(
                    type(posterior) is int
                    and 0 <= posterior <= calls - batches
                    and 0 < trial["verified_scores"] <= trial["network_scores"]
                    and trial["raw_cells"] >= trial["verified_scores"] * 2
                    and (
                        posterior == calls and batches == 0
                        if key == "pp45/" + student.V7
                        else posterior == 0
                        and batches > 0
                        and trial["cells"] == trial["raw_cells"]
                        and reductions == 2 * trial["verified_scores"]
                    ),
                    key,
                )
            else:
                reductions, calls = trial["integer_sums"], trial["network_calls"]
                images = trial["images_sha256"]
                expected = (
                    {"player"} if key.startswith("pp45/v9/") else {"native", "features", "sampler"}
                )
                check(
                    set(images) == expected
                    and all(map(digest_ok, images.values()))
                    and bool(batches) == (key != "pp45/v9/pure"),
                    key,
                )
            check(
                all(type(v) is int for v in (calls, batches, reductions, trial["cells"]))
                and 0 <= batches <= calls <= steps
                and calls > 0
                and reductions % 2 == 0
                and (
                    2 * batches <= reductions <= trial["cells"]
                    if batches
                    else reductions == trial["cells"] == 0
                )
                and trial["coverage"] == ("partial" if batches else "unchanged"),
                key,
            )
            record(key, name, group + "_reduction" if batches else "unchanged")

    name = "gd-policy.json"
    data = load(name)
    check(
        data["schema"] == "playlemma.gd-policy/v1"
        and data["equivalence"] == "pass"
        and data["library_sha256"] == cpu_digest
        and digest_ok(data["dense_library_sha256"])
        and data["protocol_sha256"] == gd_policy.LOCKS
        and 0 < data["elapsed_ns"] <= gd_policy.BUDGET_NS
        and [t["id"] for t in data["trials"]] == list(gd_policy.CASES),
        name,
    )
    for trial in data["trials"]:
        key = trial["id"]
        verify_replay(trial, key, gd_policy)
        config = policies[key]["config"]
        calls = trial["native_calls"]
        check(
            trial["decision"] == "retain_original"
            and type(calls) is int
            and calls == len(trial["native_ns"]) == sum(g["calls"] for g in trial["games"])
            and all(type(t) is int and t > 0 for t in trial["native_ns"])
            and trial["coverage"] == ("partial" if calls else "unchanged"),
            key,
        )
        for i, g in enumerate(trial["games"]):
            count, scores = g["calls"], g["verified_scores"]
            check(
                g["level"] == i + 2
                and sorted(g["order"]) == list(range(4))
                and type(count) is type(scores) is int
                and 0 <= count <= g["steps"]
                and (2 * count <= scores if count else scores == 0),
                key,
            )
            if config == "mean-7":
                check(scores <= 8 * count, key)
        if calls:
            scope = "ensemble_mean" if config == "mean-7" else "certificate_choice"
            check(
                (config in gd_policy.SEARCH or config == "mean-7") and trial["scope"] == scope,
                key,
            )
        else:
            scope = "unchanged"
            check(trial["scope"] not in ("certificate_choice", "ensemble_mean"), key)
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
            check(
                value_trial.evaluate_pair(pair["original"], pair["candidate"]) == pair,
                key,
            )
        record(key, name, "phase2_scores")
        rows[key]["timing_gate"] = "pass" if all(p["verdict"] == "pass" for p in pairs) else "hold"
    check(
        len(confirm["trials"]) == len(value_trial.NETWORKS) * len(value_trial.SEEDS),
        name,
    )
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
        check(
            len(row["evidence"]) == len(set(row["evidence"])),
            f"duplicate evidence for {key}",
        )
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
