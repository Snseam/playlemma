"""Offline SHA-256 audit. Run from this checkout with an explicit data directory.

python3 -B -S -m benchmarks.backend.external_audit --assets ../playlemma

Only this checkout supplies declarations and pins. The data directory supplies
opaque bytes, even for Python, JavaScript, JSON, native code and archives.
"""

import argparse
import ast
import errno
import json
import os
import re
import stat
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path

from benchmarks.backend import inventory

DD = "research/doudizhu/cache/"
GD = "research/guandan/cache/"
PP = inventory.PP
ROLES = ("landlord", "landlord_down", "landlord_up")
BUNDLE = DD + "fpdou.zip"
BUNDLED = ("FPDou", "PerfectDou", "PerfectDou codec")


@contextmanager
def regular_file(root, relative):
    """Walk even the supplied root component by component, without resolving links."""
    path = Path(relative)
    if not root or not path.name or path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe asset name")
    base = Path(root)
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = None
        for part in (".", *base.parts, *path.parts[:-1]):
            parent = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("expected a regular file without links")
        fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(fd)
            if not os.path.samestat(info, opened) or not stat.S_ISREG(opened.st_mode):
                raise ValueError("file replaced")
            yield stream
            after = os.fstat(fd)
            if (opened.st_size, opened.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
                raise ValueError("file changed during audit")


def inspect_file(root, path, pins):
    """No cache lookup, fallback, parsing, extraction or execution."""
    if any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in pins.values()):
        return {"integrity": "invalid_pin", "sources": sorted(pins)}
    if len(set(pins.values())) > 1:
        return {"integrity": "conflicting_pins", "pins": pins}
    try:
        with regular_file(root, path) as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except FileNotFoundError:
        return {"integrity": "missing", "pins": pins}
    except ValueError:
        return {"integrity": "unsafe", "pins": pins}
    except OSError as exc:
        unsafe = exc.errno in (errno.ELOOP, errno.ENOTDIR)
        return {"integrity": "unsafe" if unsafe else "unreadable", "pins": pins}
    actual = digest.hexdigest()
    status = "unpinned" if not pins else "verified" if actual in pins.values() else "mismatch"
    return {"integrity": status, "pins": pins, "sha256": actual}


def lock(path, field=None, *, keys=()):
    """Read a tracked JSON map or one top-level literal assignment, never an adapter."""
    try:
        with regular_file(inventory.ROOT, path) as stream:
            data = stream.read()
        if field is None:
            value = json.loads(data)
            for key in keys:
                value = value[key]
            return value if isinstance(value, dict) else {}
        (node,) = (
            n.value
            for n in ast.parse(data).body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == field for t in n.targets)
        )
        if field == "FILES":
            # The first tuple element builds a URL. Only the digest is a literal.
            return {
                ast.literal_eval(key): ast.literal_eval(pair.elts[1])
                for key, pair in zip(node.keys, node.values)
            }
        value = ast.literal_eval(node)
        return value if isinstance(value, dict) else {field: value}
    except (OSError, ValueError, TypeError, SyntaxError, AttributeError, LookupError):
        return {}  # Required entries will be marked invalid_pin.


def declarations():
    """Explicit inference files and separate reference/build artifacts per dependency."""
    groups = {
        name: {"declaration": source, "required": [], "supplemental": []}
        for name, source in inventory.EXTERNAL.items()
    }
    pins = {}

    def add(name, path, expected, *, extra=False):
        groups[name]["supplemental" if extra else "required"].append(path)
        pins[path] = expected

    model = inventory.EXTERNAL["Kuapao"]
    paired = PP + "v12_data/paired-k48/protocol.json"
    frozen = lock(paired, keys=("spec", "files"))
    add(
        "Kuapao",
        PP + "challenge/cache/model.js",
        {
            model: lock(model, "digest").get("digest"),
            paired: frozen.get("challenge/cache/model.js"),
        },
    )
    # This native build pin belongs to the historical K48 protocol only.
    add(
        "Kuapao",
        PP + "challenge/cache/sim.so",
        {paired: frozen.get("challenge/cache/sim.so")},
        extra=True,
    )
    add("Kuapao", PP + "compact/cache/sim-fma.so", {}, extra=True)
    checkpoint = PP + "runfast/checkpoint.py"
    add(
        "RunFast",
        PP + "runfast/cache/best.pt",
        {checkpoint: lock(checkpoint, "SHA").get("SHA")},
        extra=True,
    )
    sums = PP + "SHA256SUMS.json"
    meta = "runfast_data/checkpoint.json"
    add("RunFast", PP + meta, {sums: lock(sums).get(meta)})
    # Never take weights_sha256 from the supplied data directory.
    for filename in ("weights.bin", "infer.so"):
        add("RunFast", PP + "runfast/cache/" + filename, {})

    frontier = inventory.EXTERNAL["AI7 code"]
    protocol = inventory.GD + "frontier/protocol.json"
    files = lock(frontier, "FILES")
    upstream = lock(protocol, keys=("definition", "upstream"))
    for group, required, extra in (
        ("AI7 code", ["competition/mysolve.py"], []),
        ("DanZero DMC", ["dz/q_network.ckpt"], ["dz/client0.py", "dz/util.py"]),
        (
            "DanLM",
            ["lm/LICENSE", "lm/encoder.py", "lm/model.py", "lm/dansformer_v1_best_eval.pt"],
            ["lm/reference.json"],
        ),
    ):
        for name in required + extra:
            ref = upstream.get(name)
            digest = ref[1] if isinstance(ref, list) and len(ref) == 2 else None
            add(
                group, GD + name, {frontier: files.get(name), protocol: digest}, extra=name in extra
            )

    douzero = inventory.EXTERNAL["DouZero WP"]
    hashes = lock(douzero)
    residual = inventory.EXTERNAL["DouZero ResNet"]
    res = lock(residual, "DIGESTS")
    weights = inventory.EXTERNAL["FPDou"]
    digests = lock(weights, "DIGESTS")
    pd = lock(weights, "PD_SHA")
    codec = inventory.DD + "codec/files.json"
    members = lock(codec)
    add("HyperDou-Net v1.0", DD + "hd-net.pt", {weights: digests.get("hd-net.pt")})
    for group in BUNDLED:
        add(group, BUNDLE, {weights: digests.get("fpdou.zip")}, extra=True)
    for role in ROLES:
        for variant in ("WP", "ADP"):
            for suffix in ("ckpt", "onnx"):
                name = f"{variant}-{role}.{suffix}"
                add(
                    "DouZero " + variant,
                    DD + name,
                    {douzero: hashes.get(name)},
                    extra=suffix == "onnx",
                )
        add("DouZero ResNet", DD + f"Res-{role}.ckpt", {residual: res.get(role)})
        # open_weights.bundle prefers references/<basename>, then the ZIP.
        fp = f"{role}_weights.ckpt"
        add("FPDou", DD + "references/" + fp, {codec: members.get("checkpoints/final/" + fp)})
        expected = {codec: members.get(f"baselines/perfectdou/{role}.onnx"), weights: pd.get(role)}
        add("PerfectDou", DD + f"references/{role}.onnx", expected)
        add("PerfectDou", DD + f"pd-{role}.onnx", expected, extra=True)
    for member in (
        "specific_map.json",
        "action_values.json",
        "action_space.json",
        "card_type.json",
        "libCalculateLeftHands.so",
        "fpdou/env/encode.cpython-37m-x86_64-linux-gnu.so",
    ):
        name = Path(member).name
        expected = {codec: members.get(member)}
        add("PerfectDou codec", DD + "references/" + name, expected)
        add("PerfectDou codec", DD + "legacy/work/" + name, expected, extra=True)
    return groups, pins


def audit(assets):
    groups, pins = declarations()
    files = {path: inspect_file(assets, path, expected) for path, expected in pins.items()}

    def gaps(paths):
        return {
            path: files[path]["integrity"]
            for path in paths
            if files[path]["integrity"] != "verified"
        }

    for name, group in groups.items():
        issues = gaps(group["required"])
        status = "direct_match" if group["required"] and not issues else "incomplete"
        if (
            name in BUNDLED
            and set(issues.values()) == {"missing"}
            and files[BUNDLE]["integrity"] == "verified"
        ):
            status = "archive_only"
        group.update(issues=issues, supplemental_issues=gaps(group["supplemental"]), status=status)

    # Reuse the census generators without reading unrelated local assets or registries.
    policies = {}
    for row in (*inventory.pp45(), *inventory.guandan(), *inventory.doudizhu()):
        if not row["external"]:
            continue
        deps = {name: groups[name]["status"] for name in row["external"]}
        status = next(
            s for s in ("incomplete", "archive_only", "direct_match") if s in deps.values()
        )
        policies[row["id"]] = {"external": deps, "status": status, "backend": "untested"}
    return {
        "schema": 1,
        "scope": "External file digests only. Internal assets, builds and execution are out of scope.",
        "runtime": "not_checked",
        "license": "not_checked",
        "notes": [
            "direct_match covers required loose files only. Supplemental checks do not count.",
            "archive_only means the ZIP matches but some loose files are absent. No members were read.",
            "RunFast metadata and best.pt cannot authenticate exported weights.bin or infer.so here.",
            "The K48 sim.so pin is build-specific. PerfectDou codec staging and platform support require separate review.",
        ],
        "total": len(policies),
        "by_game": dict(Counter(key.split("/")[0] for key in policies)),
        "policy_counts": dict(Counter(p["status"] for p in policies.values())),
        "requirement_counts": dict(Counter(g["status"] for g in groups.values())),
        "file_counts": dict(Counter(f["integrity"] for f in files.values())),
        "policies": policies,
        "requirements": groups,
        "files": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", required=True, help="read-only root containing the declared caches"
    )
    print(json.dumps(audit(parser.parse_args().assets), indent=2, sort_keys=True, allow_nan=False))
