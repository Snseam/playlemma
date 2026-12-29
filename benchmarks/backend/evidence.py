"""Offline checks shared by the frozen census and clean-build replays."""

import json
from hashlib import sha256
from pathlib import Path

from benchmarks.backend.doudizhu import MODEL_SHA256, SEEDS, require, timing

# Hash the five Git blobs identified by the original DDZ driver at 1e5f432.
# The archived library is pinned by results.sha256.json. A rebuild supplies
# its own independent digest, since build paths and toolchains can change it.
DDZ_FILES = "b6ba6e3f7ee2b84cf65b073b4470999d1c85dc29640faf7e33bdb0946298811e"
FROZEN = json.loads(Path(__file__).with_name("results.sha256.json").read_bytes())


def archived_sources(name):
    """Read the source manifest of the recorded run, independent of today's checkout."""
    raw = (Path(__file__).with_name("results") / name).read_bytes()
    require(sha256(raw).hexdigest() == FROZEN[name], "historical report drift " + name)
    return json.loads(raw)["sources"]


def samples(stats, count, label):
    values = stats["samples_ns"]
    require(
        type(count) is int
        and count > 0
        and isinstance(values, list)
        and len(values) == count
        and all(type(t) is int and t > 0 for t in values)
        and all(type(stats[k]) is int for k in ("total_ns", "p50_ns", "p95_ns", "p99_ns"))
        and timing(values) == stats,
        label + " timing",
    )


def ddz(report, version, seed, library):
    label = f"ddz-{version}-{seed}.json"
    try:
        _ddz(report, version, seed, library)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _ddz(d, version, seed, library):
    paired = seed == SEEDS[-1]
    require(
        d["schema"] == "playlemma.ddz54-backend/v1"
        and d["backend"] == "chalkstub"
        and d["version"] == version in ("v4", "v4.1")
        and d["rules"] == "DDZ54-call-v1"
        and d["model_sha256"] == MODEL_SHA256
        and sha256(json.dumps(d["files"], sort_keys=True).encode()).hexdigest() == DDZ_FILES
        and d["library_sha256"] == library
        and d["first_seed"] == seed in SEEDS
        and d["deals"] == 16
        and d["paired"] is paired,
        "identity or batch",
    )
    require(
        all(
            type(d[k]) is int
            for k in (
                "deals",
                "first_seed",
                "steps",
                "model_calls",
                "raw_scores",
                "fallbacks",
                "peak_rss_bytes",
            )
        )
        and d["fallbacks"] == 0
        and 0 < d["model_calls"] <= d["steps"]
        and d["raw_scores"] >= d["model_calls"],
        "counts",
    )
    games = d["games"]
    require(
        isinstance(games, list)
        and len(games) == (32 if paired else 16)
        and all(
            type(g["turns"]) is int
            and 0 < g["turns"] <= 165
            and type(g["candidate_net"]) is int
            and (
                g["landlord"] is None
                and g["candidate_net"] == 0
                or type(g["landlord"]) is int
                and g["landlord"] in (0, 1, 2)
            )
            and isinstance(g["trajectory"], str)
            and len(g["trajectory"]) == 64
            and set(g["trajectory"]) <= set("0123456789abcdef")
            for g in games
        )
        and sum(g["turns"] for g in games) == d["steps"],
        "games",
    )
    require(("paired_outcomes" in d) == paired, "unexpected pairing")
    if paired:
        for a, b in zip(games[::2], games[1::2], strict=True):
            require(a == dict(b, candidate_net=-b["candidate_net"]), "paired deal")
        draws = sum(g["landlord"] is None for g in games[::2])
        net = sum(g["candidate_net"] for g in games) / len(games)
        credit = sum(
            0.5 if not g["candidate_net"] else int(g["candidate_net"] > 0) for g in games
        ) / len(games)
        require(
            d["paired_outcomes"] == {"draw_deals": draws, "team_net": net, "win_credit": credit}
            and net == 0
            and credit == 0.5,
            "paired outcomes",
        )
    require(set(d["timing"]) == {"original", "candidate"}, "timing sides")
    for side, stats in d["timing"].items():
        samples(stats, d["steps"], side)
    old, new = d["timing"]["original"], d["timing"]["candidate"]
    require(
        type(d["elapsed_s"]) in (float, int)
        and (old["total_ns"] + new["total_ns"]) / 1e9 <= d["elapsed_s"] < float("inf")
        and d["peak_rss_bytes"] > 0,
        "resources",
    )
    limits = {
        "total": 10 * new["total_ns"] <= 9 * old["total_ns"],
        "tail": 10 * new["p99_ns"] <= 11 * old["p99_ns"],
        "memory": d["peak_rss_bytes"] <= 512 * 1024**2,
        "wall": d["elapsed_s"] <= 180,
    }
    require(
        d["limits"] == limits
        and all(type(v) is bool for v in d["limits"].values())
        and d["verdict"] == ("pass" if all(limits.values()) else "hold"),
        "limits or verdict",
    )
