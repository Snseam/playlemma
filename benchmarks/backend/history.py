"""Offline PP45 factories. A fresh process isolates each native model's globals."""

import argparse
import json
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import arena
from benchmarks.backend.doudizhu import require
from benchmarks.backend.inventory import DEVELOPMENT, PP, ROOT, inventory

CASES = (
    "v11/strict-8",
    "v11/v12-pure",
    "v11/v12-strict",
    "v11/v12-time",
    *("v12/" + name for name in DEVELOPMENT),
    "v13/response",
    "v13/hybrid",
    "v14/agent-default",
    "v14/select-default",
    "v14/blend-default",
    "v14/dev6",
    "v14/dev6-packed",
    "opening/race",
    "opening/paired",
    "opening/conditional",
)


def dev_config():
    path = ROOT / PP / "v14_data"

    def read(name):
        return json.loads((path / (name + ".json")).read_bytes())

    cfg = read("heldtime")["cfg"]
    require(cfg == read("packedtime")["cfg"] == read("clock6")["cfg"], "dev6 config drift")
    packed = read("packed-check")
    require(
        packed["input"] == sha256((path / "heldtime.json").read_bytes()).hexdigest()
        and packed["source"] == sha256((ROOT / PP / "v14/packed.py").read_bytes()).hexdigest(),
        "packed implementation drift",
    )
    return cfg


def factory(case, hashes):
    group, name = case.split("/")
    if case == "v11/strict-8":
        from v11.policy import make

        return make({"model": "V11", "mode": "strict"})
    if group == "v11":
        from v12.policy import make

        return make({"model": "V11", "mode": name.removeprefix("v12-")})
    if group == "v12":
        from v12.policy import make

        model, mode = DEVELOPMENT[name]
        path = "v12_data/" + model
        return make({"model": "V12", "mode": mode, "root": path, "sha256": hashes[PP + path]})
    if group == "v13":
        from v13.compact import Hybrid
        from v13.player import Response

        return {"response": Response, "hybrid": Hybrid}[name]()
    if group == "v14":
        from v14.blend import Blend
        from v14.focused import Focus
        from v14.packed import Packed
        from v14.player import Agent
        from v14.select import Select

        path = PP + "v14_data/learn/"
        run = json.loads((ROOT / path / "report.json").read_bytes())["runs"][0]
        require(run["name"] == "net0.npz" and run["sha"] == hashes[path + run["name"]], "wrong net")
        if name in ("dev6", "dev6-packed"):
            return (Focus if name == "dev6" else Packed)(**dev_config())
        return {"agent-default": Agent, "select-default": Select, "blend-default": Blend}[name]()
    from research.pp45_league.conditional import Conditional
    from research.pp45_league.opening import Race
    from research.pp45_league.paired import Paired

    return {"race": Race, "paired": Paired, "conditional": Conditional}[name]()


def worker(case, library):
    from chalkstub.cpu import NativeCPU

    census = inventory()
    name = "pp45/" + case
    (row,) = (r for r in census["policies"] if r["id"] == name)
    require(not row["asset_issues"] and not row["external"], f"missing assets for {name}")
    hashes = {f: census["assets"][f]["sha256"] for f in row["assets"]}
    actor = factory(case, hashes)
    modules = ()
    if case == "opening/race":
        from research.pp45_league import opening

        modules = (opening,)
    report = arena.compare(name, NativeCPU(library), actor=actor, extra_modules=modules)
    return dict(report, assets=hashes)


def evaluate(library):
    digest = sha256(library.read_bytes()).hexdigest()
    trials = []
    for case in CASES:
        command = [
            sys.executable,
            "-B",
            "-m",
            "benchmarks.backend.history",
            "--library",
            str(library),
            "--case",
            case,
        ]
        trial = json.loads(subprocess.check_output(command, timeout=180))
        require(trial["player"] == "pp45/" + case, "worker identity mismatch")
        trials.append(trial)
    require(sha256(library.read_bytes()).hexdigest() == digest, "library drift")
    return {
        "schema": "playlemma.pp45-history/v1",
        "equivalence": "pass",
        "library_sha256": digest,
        "players": trials,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "scope": "Shared integer sums only, including deep continuations. No claim for "
        "specialized branches, model inference, strength or timing.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    report = worker(args.case, args.library) if args.case else evaluate(args.library)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
