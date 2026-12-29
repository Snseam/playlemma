"""Recompute decisions from raw offline trials. No library or asset imports."""

import json
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import ai7_trial, coverage, doudizhu, evidence
from benchmarks.backend import gd_lookup_trial as gd
from benchmarks.backend import value_trial as pp
from benchmarks.backend.doudizhu import require

HERE = Path(__file__).resolve().parent
REBUILD = HERE / "rebuild"
LIMIT = 512 * 1024**2


def read(path):
    return json.loads(path.read_bytes())


def pinned(name):
    data = (REBUILD / name).read_bytes()
    digest = read(HERE / "rebuild.sha256.json")[name]
    require(sha256(data).hexdigest() == digest, "rebuild drift " + name)
    return json.loads(data)


def check_fixed(name, report):
    # Only deterministic outputs are frozen. Timings and image hashes may change.
    require(gd.fingerprint(report) == gd.fingerprint(pinned(name)), "replay drift " + name)


def faults(rows):
    require(set(rows) == {"missing", "damaged"}, "fault coverage")
    for row in rows.values():
        require(
            type(row["fallbacks"]) is type(row["native_calls"]) is type(row["action"]) is int
            and row["fallbacks"] == 1
            and row["native_calls"] == 0
            and row["action"] >= 0,
            "false native hit",
        )
    require(rows["missing"]["action"] == rows["damaged"]["action"], "fallback action")


def verify_controls(folder):
    before, after = (read(folder / f"coverage-{name}.json") for name in ("before", "after"))
    check_fixed("coverage-before.json", before)
    check_fixed("coverage-after.json", after)
    require(
        set(before) == set(after) == {"missing_sample", "p99", "limits", "model", "games"},
        "incomplete mutation set",
    )
    for key, row in before.items():
        require(
            row["result"] == "admitted"
            and after[key] == dict(row, result="rejected")
            and len(row["sha256"]) == 64,
            "mutation result",
        )
    require(len({r["sha256"] for r in before.values()}) == 5, "duplicate fixture")
    old = read(folder / "fault-old.json")
    check_fixed("fault-old.json", old)
    require(
        old
        == {
            "net1": {
                "control": 0,
                "restored": True,
                "missing": {"action": None, "error": "DenseUnavailable"},
                "damaged": {"action": None, "error": "ValueError"},
            }
        },
        "lost original failure",
    )
    fixed = read(folder / "fault-fixed.json")
    check_fixed("fault-fixed.json", fixed)
    require(set(fixed) == {"net1", "net2", "v4", "v4.1"}, "fault coverage")
    for key, row in fixed.items():
        faults({k: row[k] for k in ("missing", "damaged")})
        require(
            row["restored"] is True
            and row["control"] == row["missing"]["action"] == (67 if key.startswith("v") else 0),
            "control or shutdown drift",
        )


def verify_value(record, seeds, pin, *, pairs=None, legacy=False):
    require(seeds in (pp.SEEDS, pp.CONFIRMATION), "PP seed set")
    if legacy:
        require(seeds == pp.SEEDS and pairs is None and "processes" not in record, "PP legacy")
    else:
        require(pairs is not None, "PP pairs")
    frozen = (
        pinned("value-confirm.json")
        if seeds == pp.CONFIRMATION
        else read(coverage.RESULTS / "value.json")
    )["trials"]
    require(
        record["schema"] == "playlemma.pp45-value/v1"
        and record["library_sha256"] == pin
        and record["equivalence"] == "pass"
        and (record["python"], record["machine"]) == ("3.12.12", "arm64"),
        "value identity",
    )
    expected = [(net, first) for net in pp.NETWORKS for first in seeds]
    walls = {}
    if pairs is not None:
        check_fixed("pp-confirm.json" if seeds == pp.CONFIRMATION else "pp-pairs.json", pairs)
        require(set(pairs["faults"]) == {"ddz", *pp.NETWORKS}, "fault scope")
        for rows in pairs["faults"].values():
            faults(rows)
        require(len(pairs["pairs"]) == len(expected), "pair count")
        require(
            type(record["parent_peak_rss_bytes"]) is int
            and 0 < record["parent_peak_rss_bytes"] <= LIMIT,
            "PP parent RSS",
        )
        processes = [
            (net, first, side)
            for net, first in expected
            for side in (
                ("original", "candidate") if first == seeds[0] else ("candidate", "original")
            )
        ]
        for meta, process in zip(processes, record["processes"], strict=True):
            require(
                meta == (process["name"], process["seed"], process["side"])
                and type(process["wall_ns"]) is int
                and 0 < process["wall_ns"] <= 180 * 10**9,
                "process coverage",
            )
            walls[meta] = process["wall_ns"]
    decisions = {net: "local_trial" for net in pp.NETWORKS}
    for i, ((net, first), pair) in enumerate(zip(expected, record["trials"], strict=True)):
        original, candidate = pair["original"], pair["candidate"]
        require(pair == pp.evaluate_pair(original, candidate), "PP verdict")
        require((candidate["name"], candidate["seed"]) == (net, first), "PP schedule")
        require(
            candidate["model_sha256"] == frozen[i]["candidate"]["model_sha256"],
            "PP model",
        )
        for side in ("original", "candidate"):
            row = pair[side]
            evidence.samples(row["timing"], row["steps"], net)
            require(
                row["deals"] == pp.DEALS
                and 0 < row["choices"] <= row["steps"]
                and all(
                    type(row[k]) is int
                    for k in (
                        "deals",
                        "choices",
                        "peak_rss_bytes",
                        "native_calls",
                        "verified_scores",
                    )
                )
                and row["peak_rss_bytes"] > 0
                and original["verified_scores"] == 0,
                net,
            )
            if pairs is not None:
                require(row["timing"]["total_ns"] <= walls[net, first, side], "PP wall time")
                require(
                    type(row["fallbacks"]) is int and row["fallbacks"] == 0,
                    "PP fallback",
                )
            for field in ("choices", "steps", "trajectory_sha256", "native_calls", "verified_scores"):
                require(row[field] == frozen[i][side][field], f"PP frozen {field}")
        if pairs is not None:
            block = pairs["pairs"][i]
            require((block["name"], block["first"]) == (net, first), "PP pair identity")
            a, b = block["sides"]
            for seat, result in enumerate((a, b)):
                require(
                    result["side"] == seat
                    and 0 < result["used"] <= candidate["choices"]
                    and len(result["net"]) == pp.DEALS
                    and 0 <= result["wins"] <= pp.DEALS
                    and all(
                        result[k] == candidate[k]
                        for k in (
                            "steps",
                            "trajectory_sha256",
                            "native_calls",
                            "verified_scores",
                            "fallbacks",
                        )
                    ),
                    "PP paired trace",
                )
            require(
                a["net"] == [-n for n in b["net"]]
                and a["wins"] + b["wins"] == pp.DEALS
                and a["used"] + b["used"] == candidate["choices"]
                and all(type(v) is int for v in a["net"] + b["net"]),
                "PP settlement",
            )
        if pair["verdict"] != "pass":
            decisions[net] = "retain_original"
    return decisions


def verify_ai7(report, pin):
    require(
        report["source_sha256"] == ai7_trial.PIN
        and report["library_sha256"] == pin
        and report["scope"] == "final_argmax_only"
        and report["schema"] == "playlemma.ai7-order/v1"
        and type(report["elapsed_ns"]) is type(report["peak_rss_bytes"]) is int
        and 0 < report["elapsed_ns"] <= 180 * 10**9
        and 0 < report["peak_rss_bytes"] <= LIMIT,
        "AI7 identity",
    )
    elapsed = 0
    frozen = pinned("ai7.json")["trials"]
    for mode, row, baseline in zip(("default", "safe"), report["trials"], frozen, strict=True):
        games = row["games"]
        require(
            row["id"] == "guandan/AI7/" + mode
            and row["decision"] == "retain_original"
            and len(games) == ai7_trial.COUNT
            and 0 < row["native_calls"] == sum(g["native_calls"] for g in games)
            and row["keys"] >= 2 * row["native_calls"] >= 2 * row["ties"] >= 0,
            "AI7 counts",
        )
        for i, game in enumerate(games):
            order = game["order"]
            require(
                game["seed"] == ai7_trial.FIRST + i
                and game["level"] == i + 2
                and 0 < game["native_calls"] <= game["steps"] <= 440
                and 0 <= game["guard_changes"] <= game["guard_eligible"] <= game["steps"]
                and (mode == "safe" or not game["guard_eligible"])
                and sorted(order) == list(range(4))
                and all(type(n) is int for n in order + game["scores"])
                and all(len(game[k]) == 64 for k in ("trace_sha256", "scores_sha256")),
                "AI7 game",
            )
            points = 4 - order.index(order[0] ^ 2)
            require(
                game["scores"] == [points if seat % 2 == order[0] % 2 else -points for seat in range(4)],
                "AI7 settlement",
            )
        require(
            gd.fingerprint(dict(row, timing=None)) == gd.fingerprint(dict(baseline, timing=None)),
            "AI7 replay drift",
        )
        for side in ("original", "candidate"):
            evidence.samples(row["timing"][side], sum(g["steps"] for g in games), row["id"])
            elapsed += row["timing"][side]["total_ns"]
    require(elapsed <= report["elapsed_ns"], "AI7 wall time")


def verify(folder, libraries, *, confirmation=True, ai7=True):
    coverage.summary()
    verify_controls(folder)
    require(
        set(libraries) == {"cpu", "dense", "dense_fixed", "gd"}
        and all(gd.digest(pin) and pin != "0" * 64 for pin in libraries.values()),
        "invalid image hashes",
    )
    decisions = {}
    for version in ("v4", "v4.1"):
        key = f"doudizhu/{version}/v2-bid"
        decisions[key] = "local_trial"
        for first in doudizhu.SEEDS:
            name = f"ddz-{version}-{first}.json"
            report = read(folder / name)
            evidence.ddz(report, version, first, libraries["dense"])
            require(
                (report["python"], report["machine"]) == ("3.12.12", "arm64"),
                "DDZ host",
            )
            baseline = read(coverage.RESULTS / name)
            for field in (
                "games",
                "steps",
                "model_calls",
                "raw_scores",
                "files",
                "rules",
            ):
                require(report[field] == baseline[field], f"{name} {field}")
            if report["verdict"] != "pass":
                decisions[key] = "retain_original"
    verify_value(read(folder / "value.json"), pp.SEEDS, libraries["dense"], legacy=True)
    for name, pairs, seeds in (
        ("value-fixed", "pp-pairs", pp.SEEDS),
        ("value-confirm", "pp-confirm", pp.CONFIRMATION),
    ):
        if not confirmation and seeds == pp.CONFIRMATION:
            for net in pp.NETWORKS:
                key = "pp45/phase2/" + net
                if decisions[key] == "local_trial":
                    decisions[key] = "confirmation_not_run"
            continue
        trial = verify_value(
            read(folder / (name + ".json")),
            seeds,
            libraries["dense_fixed"],
            pairs=read(folder / (pairs + ".json")),
        )
        for net, verdict in trial.items():
            key = "pp45/phase2/" + net
            if decisions.get(key) != "retain_original":
                decisions[key] = verdict
    reports = [read(folder / f"gd-lookup-{i}.json") for i in (1, 2)]
    require(reports[0]["library_sha256"] == libraries["gd"], "GD image")
    decisions.update(gd.joint(reports))
    paired = read(folder / "gd-pairs.json")
    check_fixed("gd-pairs.json", paired)
    faults(paired["faults"])
    require(paired["id"] == gd.CASES[0], "paired GD policy")
    games = reports[0]["audit"]["cases"][paired["id"]]
    for game, proof in zip(games, paired["games"], strict=True):
        a, b = proof["sides"]
        for side, row in enumerate((a, b)):
            require(
                proof["seed"] == game["seed"]
                and row["side"] == side
                and row["fallbacks"] == 0
                and row["used"] > 0
                and a["used"] + b["used"] == game["lookups"]
                and row["net"] == game["scores"][side]
                and row["won"] is (game["order"][0] % 2 == side)
                and all(row[k] == game[k] for k in ("trace_sha256", "steps", "lookups")),
                "GD pair",
            )
    if ai7:
        verify_ai7(read(folder / "ai7.json"), libraries["cpu"])
    return decisions


def archived():
    pins = read(HERE / "rebuild.sha256.json")
    require(set(pins) == {p.name for p in REBUILD.glob("*.json")}, "rebuild file set")
    for name, digest in pins.items():
        require(
            sha256((REBUILD / name).read_bytes()).hexdigest() == digest,
            "rebuild drift " + name,
        )
    return verify(REBUILD, read(REBUILD / "build.json")["libraries"])


if __name__ == "__main__":
    print(json.dumps(archived(), indent=2, sort_keys=True))
