"""Rebuild the submitted Git snapshots and write NEW measurements outside the checkout."""

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tarfile
from contextlib import suppress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from benchmarks.backend import doudizhu, gd_policy
from benchmarks.backend.doudizhu import require
from benchmarks.backend.inventory import PP, ROOT, inspect_asset
from benchmarks.backend.rebuild_audit import HERE, pinned, read, verify

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def archive(repo, rev, target):
    require(re.fullmatch("[0-9a-f]{40}", rev), "use a full Git commit")
    data = subprocess.check_output(["git", "-C", repo, "archive", "--format=tar", rev])
    with tarfile.open(fileobj=BytesIO(data)) as files:
        files.extractall(target, filter="data")
    return target


def stage_pp(app, assets):
    pins = read(app / PP / "SHA256SUMS.json")
    for name in ("value_1", "value_2", "opponent_model"):
        filename = f"phase2_data/{name}.json"
        expected = pins[filename]
        path = PP + filename
        require(
            inspect_asset(assets, path, {"release": expected})["integrity"] == "verified",
            path,
        )
        data = (assets / path).read_bytes()
        require(sha256(data).hexdigest() == expected, path)
        target = app / path
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as file:
            file.write(data)


def run_group(cmd, *, timeout, input=None, **kwargs):
    # Killing /usr/bin/time alone leaves its Python workers writing into the replay.
    stdin = subprocess.PIPE if input is not None else None
    with subprocess.Popen(cmd, stdin=stdin, start_new_session=True, **kwargs) as child:
        try:
            stdout, stderr = child.communicate(input=input, timeout=timeout)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            raise
        return subprocess.CompletedProcess(cmd, child.returncode, stdout, stderr)


def run(args, tmp):
    meta = pinned("build.json")
    require(
        (platform.system(), platform.machine(), platform.python_version())
        == ("Darwin", "arm64", "3.12.12"),
        "the frozen timing protocol requires Apple Silicon CPython 3.12.12",
    )
    env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG") if k in os.environ}
    env.update({k: "1" for k in THREADS})
    env.update(PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    gd_version = subprocess.check_output(
        [
            args.gd_python,
            "-IsB",
            "-c",
            "import numpy,platform; print(platform.python_version(), numpy.__version__)",
        ],
        env=env,
        cwd=tmp,
        text=True,
    )
    require(
        gd_version.strip() == "3.12.11 2.3.0",
        "GD108 requires CPython 3.12.11 and NumPy 2.3.0",
    )
    original = archive(ROOT, meta["original_application"], tmp / "original")
    app = archive(ROOT, meta["application"], tmp / "app")
    fixed = archive(ROOT, meta["fixed_application"], tmp / "fixed")
    cs = archive(args.framework, meta["framework"], tmp / "cs")
    cs_fixed = archive(args.framework, meta["fixed_framework"], tmp / "cs-fixed")
    for tree in (app, fixed):
        stage_pp(tree, args.assets)
    gd_policy.validate(args.assets)
    out = args.out
    out.mkdir()
    stats = {}

    def measure(name, tree, framework, *cmd, gd=False, control=False, timeout=180):
        python = args.gd_python if gd else sys.executable
        driver = ["-"] if control else ["-m", "benchmarks.backend." + cmd[0]]
        params = cmd if control else cmd[1:]
        path = str(tree / PP) if gd else f"{tree / PP}{os.pathsep}{framework}"
        start = perf_counter_ns()
        with (out / (name + ".json")).open("xb") as log:
            result = run_group(
                [
                    "/usr/bin/time",
                    "-l",
                    python,
                    "-Bs" if gd else "-BS",
                    *driver,
                    *params,
                ],
                cwd=tree,
                stdout=log,
                stderr=subprocess.PIPE,
                env=dict(env, PYTHONPATH=path),
                input=(HERE / "rebuild_controls.py").read_bytes() if control else None,
                timeout=timeout,
            )
        wall = perf_counter_ns() - start
        errors = result.stderr.decode()
        if result.returncode and not (
            name.startswith("ddz-")
            and result.returncode == 1
            and read(out / (name + ".json"))["verdict"] == "hold"
        ):
            raise RuntimeError(name + "\n" + errors)
        peak = re.search(r"(\d+)\s+maximum resident set size", errors)
        require(peak and int(peak[1]) > 0, "missing process peak")
        stats[name] = {"wall_ns": wall, "command_peak_rss_bytes": int(peak[1])}
        print(name, stats[name], flush=True)

    measure("coverage-before", original, cs, "coverage", control=True)
    measure("coverage-after", app, cs, "coverage", control=True)
    build, corrected = tmp / "build", tmp / "corrected"

    def command(*cmd):
        run_group(cmd, cwd=tmp, env=env, timeout=180).check_returncode()

    for src, dest in ((cs, build), (cs_fixed, corrected)):
        command(
            "cmake",
            "-S",
            src,
            "-B",
            dest,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
            "-DPython3_EXECUTABLE=" + sys.executable,
        )
        targets = ["chalkstub_dense"]
        if src == cs:
            targets += ["chalkstub_cpu", "feature_rows_test", "record_lookup_test"]
        command("cmake", "--build", dest, "--target", *targets)
        tests = (
            "^(python_dense|python_cpu|feature_rows|record_lookup)$"
            if src == cs
            else "^python_dense$"
        )
        command(
            "ctest",
            "--test-dir",
            dest,
            "-R",
            tests,
            "--no-tests=error",
            "--output-on-failure",
        )

    dense = build / "libchalkstub_dense.dylib"
    repaired = corrected / dense.name
    cpu = build / "libchalkstub_cpu.dylib"
    lookup = build / "gd.dylib"
    command(
        "clang++",
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-shared",
        "-I",
        cs / "include",
        *[
            app / "benchmarks/backend" / (name + ".cpp")
            for name in ("gd_moves", "gd_rows", "gd_lookup")
        ],
        "-o",
        lookup,
    )
    images = {"dense": dense, "dense_fixed": repaired, "cpu": cpu, "gd": lookup}

    def hashes():
        return {key: sha256(path.read_bytes()).hexdigest() for key, path in images.items()}

    pins = hashes()
    measure("fault-old", app, cs, "old", dense, control=True)
    measure("fault-fixed", fixed, cs_fixed, "fixed", repaired, control=True)
    for version in ("v4", "v4.1"):
        for first in doudizhu.SEEDS:
            measure(
                f"ddz-{version}-{first}",
                app,
                cs,
                "doudizhu",
                "--library",
                dense,
                "--first",
                str(first),
                "--version",
                version,
            )
    measure("value", app, cs, "value_trial", "--library", dense)
    measure("value-fixed", fixed, cs_fixed, "value_trial", "--library", repaired)
    measure("pp-pairs", fixed, cs_fixed, "replay_checks", "--library", repaired)
    if not args.skip_confirmation:
        for name, module in (
            ("value-confirm", "value_trial"),
            ("pp-confirm", "replay_checks"),
        ):
            measure(name, fixed, cs_fixed, module, "--library", repaired, "--confirmation")
    for attempt in ("1", "2"):
        measure(
            "gd-lookup-" + attempt,
            app,
            cs,
            "gd_lookup_trial",
            "--library",
            lookup,
            "--assets",
            args.assets,
            "--attempt",
            attempt,
            gd=True,
            timeout=270,
        )
    measure(
        "gd-pairs",
        fixed,
        cs_fixed,
        "replay_checks",
        "--assets",
        args.assets,
        "--library",
        lookup,
        gd=True,
    )
    if args.source:
        extra = archive(ROOT, meta["ai7_application"], tmp / "extra")
        measure("ai7", extra, cs, "ai7_trial", "--source", args.source, "--library", cpu)
    require(pins == hashes(), "compiled image changed during replay")
    decisions = verify(out, pins, confirmation=not args.skip_confirmation, ai7=bool(args.source))
    result = {
        "libraries": pins,
        "commands": stats,
        "decisions": decisions,
        "ai7": "order_only" if args.source else "not_run",
        "confirmation": "not_run" if args.skip_confirmation else "regression_only",
    }
    (out / "run.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(decisions, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("framework", "assets", "gd-python", "out"):
        parser.add_argument("--" + option, required=True, type=lambda p: Path(p).absolute())
    parser.add_argument(
        "--source", type=lambda p: Path(p).absolute(), help="explicit reviewed AI7 file"
    )
    parser.add_argument("--skip-confirmation", action="store_true")
    args = parser.parse_args()
    require(
        not args.out.resolve().is_relative_to(ROOT) and not args.out.exists(),
        "use a new output directory outside this checkout",
    )
    args.assets = args.assets.resolve(strict=True)
    with TemporaryDirectory() as tmp:
        run(args, Path(tmp).resolve())
