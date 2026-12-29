"""Authenticate local data without importing code from it or opening archives."""

import argparse
import json
import platform
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import ai7_trial, external_audit
from benchmarks.backend.doudizhu import require
from benchmarks.backend.inventory import GD, PP, ROOT, inspect_asset, inventory


def collect(assets, source):
    assets = assets.resolve(strict=True)
    census = inventory()
    observed, locations = {}, {}
    for path, spec in census["assets"].items():
        if spec["integrity"] == "verified":
            item, root = spec, ROOT
        else:
            item, root = inspect_asset(assets, path, spec["pins"]), assets
        observed[path] = item["integrity"]
        if item["integrity"] == "verified":
            locations[path] = root / path

    def document(path):
        raw = locations[path].read_bytes()
        require(
            {sha256(raw).hexdigest()} == set(census["assets"][path]["pins"].values()),
            path,
        )
        return json.loads(raw)

    # Recheck actual routing values, not just the existence of policy files.
    routes = {}
    for mode in ("pure", "strict", "time", "deep"):
        folder = "paired-k48" if mode == "deep" else "formal-" + mode
        path = PP + "v12_data/" + folder + "/protocol.json"
        cfg = document(path)["spec"]["matches"][0]["first"]
        require(
            cfg["model"] == "V12" and cfg["mode"] == ("time" if mode == "deep" else mode),
            "unexpected V12 mode",
        )
        for key, field in (("root", "sha256"), ("roller", "roller_sha")):
            if key in cfg:
                target = PP + cfg[key]
                require(
                    set(census["assets"][target]["pins"].values()) == {cfg[field]},
                    target,
                )
        routes["v12/" + mode] = {
            k: cfg[k]
            for k in ("root", "roller", "worlds", "late_n", "threshold", "mode")
            if k in cfg
        }
        if "alt" in cfg:
            routes["v12/" + mode]["worlds_by_phase"] = {k: v["n"] for k, v in cfg["alt"].items()}
    selected = document(PP + "v11_data/selected/player.json")
    require(
        set(census["assets"][PP + selected["filter"]]["pins"].values()) == {selected["filter_sha"]},
        "V11 selected filter",
    )
    routes["v11/selected"] = {
        phase: {k: selected[phase][k] for k in ("top", "worlds")}
        for phase in ("opening", "follow", "renew", "end")
    }
    choice = document(PP + "league13_data/choice.json")["tag"]
    require(choice == "safe", "adaptive tag changed")
    net = PP + "league13_data/" + choice + ".npz"
    require(
        {document(PP + "league13_data/gpu.json")["runs"][choice]["sha"]}
        == set(census["assets"][net]["pins"].values()),
        "selected network",
    )
    routes["league13/adaptive"] = net
    v14 = PP + "v14_data/"
    settings = [
        document(v14 + name + ".json")["cfg"] for name in ("heldtime", "packedtime", "clock6")
    ]
    require(settings[0] == settings[1] == settings[2], "V14 routing")
    packed = document(v14 + "packed-check.json")
    require(
        packed["input"] == sha256(locations[v14 + "heldtime.json"].read_bytes()).hexdigest()
        and packed["source"] == sha256((ROOT / PP / "v14/packed.py").read_bytes()).hexdigest(),
        "V14 packed source",
    )
    runs = document(v14 + "learn/report.json")["runs"]
    for row in runs:
        path = v14 + "learn/" + row["name"]
        require(set(census["assets"][path]["pins"].values()) == {row["sha"]}, path)
    require(runs[0]["name"] == "net0.npz", "V14 default")
    routes["v14/dev6"] = settings[0]
    routes["v14/networks"] = [row["name"] for row in runs]
    dev = document(PP + "v10_data/devspec2.json")
    routes["v10/spec"] = {
        k: {f: cfg[f] for f in ("worlds", "top", "path", "sha256")} for k, cfg in dev.items()
    }
    for name, cfg in routes["v10/spec"].items():
        path = PP + cfg["path"]
        if name in ("M-deep", "L-deep"):
            require(set(census["assets"][path]["pins"].values()) == {cfg["sha256"]}, name)
            cfg["integrity"] = observed[path]
        else:
            cfg["integrity"] = inspect_asset(assets, path, {"devspec2": cfg["sha256"]})["integrity"]
    record = document(GD + "v9/model.json")
    for key, path in (("weights", "policy.bin"), ("secondary_sha256", "s2/net-11.bin")):
        require(
            {record[key]} == set(census["assets"][GD + "v9/" + path]["pins"].values()),
            "V9 head",
        )
    routes["guandan/v9/mean-7"] = ["policy.bin", "s2/net-11.bin"]
    for group, name in (
        ("adapt", "calibration"),
        ("dynamic", "policies"),
        ("kl", "duel_policies"),
        ("kl", "policies"),
    ):
        path = "benchmarks/pp45_" + group + "/" + name + ".json"
        if path in locations:
            routes[path] = {"archived_runs": len(document(path)["runs"])}
    ext = external_audit.audit(assets)
    local = external_audit.audit(ROOT)
    files = {
        p: ("verified" if local["files"][p]["integrity"] == "verified" else f["integrity"])
        for p, f in ext["files"].items()
    }
    code = external_audit.GD + ai7_trial.SOURCE
    if source is not None:
        require(sha256(source.read_bytes()).hexdigest() == ai7_trial.PIN, "AI7 pin")
        files[code] = "verified"
    return {
        "internal": observed,
        "checkout": census["required_asset_counts"],
        "internal_counts": dict(Counter(observed.values())),
        "routes": routes,
        "external": files,
        "external_counts": dict(Counter(files.values())),
        "host": [platform.system(), platform.machine(), platform.python_version()],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.assets, args.source), sort_keys=True, indent=2))
