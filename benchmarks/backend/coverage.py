"""Reconcile the local policy census with the frozen offline replay evidence."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import (
    choices,
    compact,
    continuation,
    danzero,
    danzero_trial,
    dz_choice,
    endings,
    evidence,
    external_audit,
    gd_lookup_trial,
    gd_policy,
    gd_safe,
    gd_trial,
    hd_choice,
    history,
    initiative,
    initiative_trial,
    linear,
    pass_trial,
    phase2,
    ranking,
    root_trial,
    student,
    v7_trial,
    v14_column_trial,
    v14_trial,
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
        try:
            data = (folder / name).read_bytes()
            report = json.loads(data)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name}: unreadable evidence") from exc
        check(isinstance(report, dict), name)
        hashes[name] = sha256(data).hexdigest()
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
            evidence.ddz(
                d, version, seed, "ae9f19a18a56cf5780325be8ae042606060db3046b8db1a86de84eb1b3b21ad2"
            )
            verify_asset("engines/doudizhu/compact.json", d["model_sha256"])
            check(d["verdict"] == "pass" and hashes[name] == evidence.FROZEN[name], name)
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

    def verify_replay(trial, key, module, *, external=False):
        verify_games(trial, module.FIRST, module.COUNT)
        check(bool(policies[key]["external"]) == external, key)
        if not external:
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

    # Preserve the earlier negative result for native scoring. These six
    # policies now use the shared lookup only for the selected declaration.
    names = ("gd-lookup-trial.json", "gd-lookup-repeat.json")
    decisions = gd_lookup_trial.joint([load(name) for name in names])
    check(
        [hashes[name] for name in names]
        == [
            "348331502bfb52f13e596d148afffe945a60a0cb9797036fbff50f24f1c84d8b",
            "5f273a46fdd72e2172f294659298081000c28c47c0739e020c789d60b78ff3eb",
        ],
        "GD108 lookup drift",
    )
    for key, decision in decisions.items():
        row = rows[key]
        check(row["status"] == "unchanged" and row["evidence"] == ["gd-policy.json"], key)
        row["evidence"].extend(names)
        row["action_trials"] = {"lookup": decision}
        row["status"] = "declaration_lookup"

    groups, pins = external_audit.declarations()
    for report, module, cases in (
        ("dz-choice", dz_choice, dz_choice.CASES),
        ("hd-choice", hd_choice, [r["id"] for r in hd_choice.ROWS]),
        ("danzero", danzero, danzero.CASES),
    ):
        name = report + ".json"
        data = load(name)
        check(
            data["schema"] == f"playlemma.{report}/v1"
            and data["equivalence"] == "pass"
            and not data.get("gaps")
            and data["library_sha256"] == cpu_digest
            and 0 < data["elapsed_ns"] <= 180_000_000_000
            and [t["id"] for t in data["trials"]] == list(cases),
            name,
        )
        for trial in data["trials"]:
            key = trial["id"]
            steps = verify_replay(trial, key, module, external=True)
            # Only authenticated, direct inputs count. A matching download
            # archive or a cached executable cannot stand in for the weights.
            paths = {p for dep in policies[key]["external"] for p in groups[dep]["required"]}
            check(paths and set(trial["assets"]) == paths, key)
            for path, digest in trial["assets"].items():
                check(digest_ok(digest) and set(pins[path].values()) == {digest}, key)
            games = trial["games"]
            calls = trial["native_calls"]
            per_game = "native_calls" if module is hd_choice else "calls"
            score_field = "keys" if module is hd_choice else "verified_scores"
            check(
                trial["decision"] == "retain_original"
                and type(calls) is int
                and calls == sum(g[per_game] for g in games)
                and trial["keys"] == sum(g[score_field] for g in games)
                and trial["ties"] == sum(g["ties"] for g in games)
                and 0 <= trial["ties"] <= calls
                and trial["coverage"] == ("partial" if calls else "unchanged"),
                key,
            )
            for g in games:
                n, scores = g[per_game], g[score_field]
                check(
                    type(n) is type(scores) is int
                    and n >= 0
                    and (scores >= 2 * n if n else scores == 0),
                    key,
                )
            if module in (dz_choice, hd_choice):
                contract = "fixed"
                if key == dz_choice.EQUILIBRIUM:
                    contract = "play.game"
                if policies[key]["config"] == "bid123":
                    contract = "bid123"
                inference = Counter()
                for g in games:
                    check(all(type(n) is int and n > 0 for n in g["model_calls"].values()), key)
                    inference.update(g["model_calls"])
                    if contract == "fixed":
                        check(g["landlord"] == g["seed"] % 3 and g["bid"] == 1, key)
                    elif contract == "play.game":
                        check(0 <= g["plan_actions"] <= g["plan_checks"] == g["steps"], key)
                check(
                    trial["scope"] == "order_only"
                    and trial["entrypoint"] == policies[key]["entrypoint"]
                    and trial["contract"] == contract
                    and trial["model_calls"] == dict(inference)
                    and 0 < calls == len(trial["native_ns"]) <= sum(inference.values())
                    and all(type(t) is int and t > 0 for t in trial["native_ns"]),
                    key,
                )
                if module is hd_choice:
                    sites = {"objective"} if policies[key]["version"] == "FPDou" else {"token"}
                    if contract == "bid123":
                        sites.add("bid")
                    check(
                        set(trial["sites"]) == sites
                        and calls == sum(trial["sites"].values())
                        and all(type(n) is int and n > 0 for n in trial["sites"].values())
                        and trial["sites"].get("bid", 0) == inference["bid_tokens"],
                        key,
                    )
                else:
                    deps = {dep.removeprefix("DouZero ") for dep in policies[key]["external"]}
                    check(calls <= steps and dict(inference) == dict.fromkeys(deps, calls), key)
            else:
                check(
                    trial["scope"] == "final_argmax_only"
                    and 0 < calls <= steps
                    and all(
                        g["level"] == i + 2
                        and sorted(g["order"]) == list(range(4))
                        and 0 <= g["guard_corrections"] <= g["guard_eligible"] <= g["steps"]
                        and g["calls"] <= g["steps"]
                        and (key.endswith("/safe") or not g["guard_corrections"])
                        for i, g in enumerate(games)
                    ),
                    key,
                )
            record(key, name, "external_order_only" if calls else "unchanged")

    # This is a separate float32 replay, without a native ranking library.
    # Preserve the round-five comparison and count this configuration once.
    previous = load("danzero.json")["trials"][0]
    check(previous["id"] == danzero.CASES[0], "missing DanZero control")
    key = previous["id"]
    # Freeze checkpoint, code, environment, exact games, layer hashes and the
    # first counterexample independently from the variable timing samples.
    frozen = "a33b07c76360ebe4b5b0b1c9a27efd8bedd4991c6e3f8e97a72856f8cb061484"
    for name in ("danzero-trial.json", "danzero-repeat.json"):
        raw = (folder / name).read_bytes()
        report = json.loads(raw)
        audit = report["audit"]
        check(
            danzero_trial.summarize(audit, report["pairs"], previous["games"], report["wall_ns"])
            == report,
            name,
        )
        check(
            report["decision"] == "retain_original" and report["split_decision"] == "reject", name
        )
        stable = {
            k: v for k, v in audit.items() if k not in ("profile", "elapsed_ns", "peak_rss_bytes")
        }
        pin = sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode())
        check(pin.hexdigest() == frozen, "DanZero audit drift")
        hashes[name] = sha256(raw).hexdigest()
        rows[key]["evidence"].append(name)
    rows[key]["status"] = "float32_replay"

    # The new costs cover enumeration and feature writing on this same policy.
    # Keep the earlier network verdict and the census unchanged.
    names = ("gd-trial.json", "gd-repeat.json")
    reports = []
    for name in names:
        raw = (folder / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        reports.append(json.loads(raw))
    decisions = gd_trial.joint(reports)
    check(
        decisions == {"moves": "retain_original", "rows": "local_trial"}
        and [hashes[name] for name in names]
        == [
            "8defe1ebe614925412ac0502ec4ebf8f6859fb57c31da646427e02803385e8ed",
            "730b7447ae53c55ba73ce56a08f3833b853f4c57a05032870b9922c1178ba0d6",
        ],
        "GD108 action trial drift",
    )
    rows[key]["evidence"].extend(names)
    rows[key]["action_trials"] = decisions

    # Deliberately selected branch probes are supplementary evidence. They
    # must not change the primary deal counts, coverage or speed verdicts.
    name = "endings.json"
    data = load(name)
    screen = data["guard_screen"]
    check(
        data["schema"] == "playlemma.endings/v1"
        and data["equivalence"] == "pass"
        and data["ticket_seed"] == endings.TICKETS
        and data["library_sha256"] == cpu_digest
        and 0 < data["elapsed_ns"] <= endings.BUDGET_NS
        and 1 <= len(screen) <= endings.LIMIT
        and all(
            g["seed"] == endings.FIRST + i
            and g["level"] == 2 + i % 13
            and 0 <= g["guard_corrections"] <= g["guard_eligible"] <= g["steps"]
            and bool(g["guard_corrections"]) == (i == len(screen) - 1)
            and digest_ok(g["trace_sha256"])
            and sum(g["scores"]) == 0
            for i, g in enumerate(screen)
        )
        and [t["id"] for t in data["trials"]] == [dz_choice.EQUILIBRIUM, danzero.CASES[1]],
        name,
    )
    plan, guard = data["trials"]
    verify_games(plan, endings.PLAN_SEED, 1)
    last = plan["games"][0]
    check(
        0 < last["plan_observations"] <= last["plan_checks"] == last["steps"]
        and 0 < last["plan_actions"] <= last["steps"] - last["calls"]
        and plan["contract"] == "play.game"
        and guard["games"] == [screen[-1]],
        name,
    )
    for probe in (plan, guard):
        key = probe["id"]
        game = probe["games"][0]
        required = {p for dep in policies[key]["external"] for p in groups[dep]["required"]}
        check(
            set(probe["assets"]) == required
            and all(set(pins[p].values()) == {v} for p, v in probe["assets"].items())
            and digest_ok(game["trace_sha256"])
            and sum(game["scores"]) == 0
            and 0 < probe["native_calls"] == game["calls"] <= game["steps"]
            and probe["keys"] == game["verified_scores"] >= 2 * game["calls"]
            and probe["decision"] == "retain_original"
            and all(
                len(probe["timing_ns"][k]) == game["steps"]
                and all(type(t) is int and t > 0 for t in probe["timing_ns"][k])
                for k in ("original", "candidate")
            )
            and rows[key]["status"] == "external_order_only",
            key,
        )
        record(key, name, "external_order_only")

    # The safe policy keeps the original duel solver. Reconcile this only
    # after checking both its earlier argmax and directed correction evidence.
    key = danzero.CASES[1]
    names = ("gd-safe-trial.json", "gd-safe-repeat.json")
    reports = []
    for name in names:
        raw = (folder / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        reports.append(json.loads(raw))
    decision = gd_safe.joint(reports)
    check(
        decision == "local_trial"
        and [hashes[name] for name in names]
        == [
            "ac35e349b6b30cb887a2f04619517caaa163be7f422f11f5491b872ca4f4fca6",
            "e897552ff4e5f9280c7fc51b628bcab28a22e70b2976f66a862abb9a2313ba7d",
        ],
        "GD108 safe trial drift",
    )
    rows[key]["evidence"].extend(names)
    rows[key]["action_trials"] = {"rows": decision}
    rows[key]["status"] = "float32_replay"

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
        confirm["schema"] == "playlemma.pp45-value/v1"
        and confirm["library_sha256"] == data["library_sha256"]
        and confirm["equivalence"] == "pass",
        name,
    )
    for net in value_trial.NETWORKS:
        key = "pp45/phase2/" + net
        pairs = [t for t in confirm["trials"] if t["candidate"]["name"] == net]
        check([p["candidate"]["seed"] for p in pairs] == list(value_trial.SEEDS), key)
        for pair in pairs:
            for side in ("candidate", "original"):
                trial = pair[side]
                evidence.samples(trial["timing"], trial["steps"], key)
                check(
                    trial["deals"] == value_trial.DEALS
                    and type(trial["choices"]) is int
                    and 0 < trial["choices"] <= trial["steps"]
                    and type(trial["peak_rss_bytes"]) is int
                    and trial["peak_rss_bytes"] > 0
                    and type(trial["native_calls"]) is type(trial["verified_scores"]) is int
                    and (side == "candidate" or trial["verified_scores"] == 0)
                    and digest_ok(trial["trajectory_sha256"]),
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
    # The pure policies never entered the earlier reduction paths. Keep that
    # evidence and require a complete, independently frozen score replay.
    names = ("pp45-root-trial.json", "pp45-root-repeat.json")
    reports = [load(name) for name in names]
    decisions = root_trial.joint(reports)
    check(
        [hashes[name] for name in names]
        == [
            "a164b3e4ae98043a7d3e0a16f0474bcbf2fab26bb28902828ca72d94857202f4",
            "63016ab11c0fe774d90401fad387bff7c99df846fe3c1631aaa128ff03e27dd3",
        ],
        "PP45 root trial drift",
    )
    for audit in reports[0]["audits"]:
        case, ref = audit["id"], audit["reference"]
        key = "pp45/" + case
        check(rows[key]["status"] == "unchanged" and rows[key]["evidence"], key)
        check(set(ref["assets"]) == set(policies[key]["assets"]), key)
        for path, pin in ref["assets"].items():
            verify_asset(path, pin)
        rows[key]["evidence"].extend(names)
        rows[key]["status"] = "root_scores"
        rows[key]["timing_gate"] = "pass" if decisions[case] == "local_trial" else "hold"

    # V7 never used the integer reducer. Preserve that result and admit the
    # independent pre-sort replacement only after both full replay checks.
    key = "pp45/" + student.V7
    check(
        rows[key] == {"status": "unchanged", "evidence": ["student.json"]}
        and hashes["student.json"] == v7_trial.HISTORY,
        "V7 baseline",
    )
    names = ("pp45-v7-trial.json", "pp45-v7-repeat.json")
    reports = []
    for name in names:
        raw = (folder / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        reports.append(json.loads(raw))
    decision = v7_trial.joint(reports)
    check(
        [hashes[name] for name in names]
        == [
            "caadc0866f5a7c918a1bdd2b58862ee472ffe4056b9da2ee3bd9d405d00fd37b",
            "328c6def18c8f7be633fa2f508a08510dc041aba6ef601efbdab498bccf7622d",
        ],
        "V7 trial drift",
    )
    (path,) = policies[key]["assets"]
    verify_asset(path, v7_trial.MODEL)
    rows[key]["evidence"].extend(names)
    rows[key]["status"] = "shortlist_scores"
    rows[key]["timing_gate"] = "pass" if decision == "local_trial" else "hold"

    key = pass_trial.POLICY
    check(
        rows[key] == {"status": "unchanged", "evidence": ["phase2.json"]}
        and hashes["phase2.json"] == pass_trial.HISTORY,
        "pass-search baseline",
    )
    names = ("pp45-pass-control.json", "pp45-pass-trial.json")
    for name in names:
        hashes[name] = pass_trial.sha(folder / name)
    check(
        hashes[names[0]] == pass_trial.CONTROL
        and hashes[names[1]] == "e0a8f32482ad208e8bccd6dd4e820c8f4ae48a62b8aa68218438f7aa361ddf88",
        "pass-search archive",
    )
    decision = pass_trial.joint(json.loads((folder / names[1]).read_bytes()), folder, archived=True)
    rows[key]["evidence"].extend(names)
    rows[key]["status"] = "pass_search_returns"
    rows[key]["timing_gate"] = "pass" if decision == "local_trial" else "hold"

    names = ("pp45-v14-control.json", "pp45-v14-trial.json")
    for name in names:
        hashes[name] = v14_trial.sha(folder / name)
    check(
        hashes[names[0]] == v14_trial.CONTROL
        and hashes[names[1]] == "c45c83134daba97bc34d11b4b2c0cd0eb6b70eebc2c60dac640d439e94a8f59b",
        "V14 archive",
    )
    decisions = v14_trial.joint(json.loads((folder / names[1]).read_bytes()), folder, archived=True)
    for case, decision in decisions.items():
        key = "pp45/v14/" + case
        check(rows[key] == {"status": "unchanged", "evidence": ["history.json"]}, key)
        rows[key]["evidence"].extend(names)
        rows[key]["status"] = "v14_root_scores"
        rows[key]["timing_gate"] = "pass" if decision == "local_trial" else "hold"

    names = ("pp45-v14-columns-control.json", "pp45-v14-columns-trial.json")
    for name in names:
        hashes[name] = v14_trial.sha(folder / name)
    check(
        hashes[names[0]] == v14_column_trial.CONTROL
        and hashes[names[1]] == "1ce658dfeecd8c123c3804c8d31537fe4aeb5d5c9deee5acb530e8266dc882d7",
        "V14 column archive",
    )
    dispatch = v14_column_trial.joint(
        json.loads((folder / names[1]).read_bytes()), folder, archived=True
    )
    for case, decision in dispatch.items():
        row = rows["pp45/v14/" + case]
        row["evidence"].extend(names)
        row["column_timing_gate"] = "pass" if decision == "local_trial" else "hold"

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
    # Keep historical evidence immutable even if both sides or all summaries
    # are rewritten consistently. New measurements live outside results/.
    check(hashes.keys() == evidence.FROZEN.keys(), "incomplete frozen report set")
    for name, digest in hashes.items():
        check(evidence.FROZEN[name] == digest, f"frozen report drift: {name}")
    counts = Counter(r["status"] for r in rows.values())
    return {
        "registry_scope": census["registry_scope"],
        "service_routes_outside_replay": census["service_routes_outside_replay"],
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
