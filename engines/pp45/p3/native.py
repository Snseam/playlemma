"""Private, content-addressed build for a single CPU machine."""

import ctypes as ct
from hashlib import sha256
import os
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "cache"

P, INT, U = ct.c_void_p, ct.c_int, ct.c_uint64


def library(name, extra=()):
    cpp = HERE / name
    machine = platform.machine().encode()
    flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-mcpu=native" if machine in (b"arm64", b"aarch64") else "-march=native",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-shared",
        "-fPIC",
    ]
    inputs = subprocess.check_output([x for x in flags if x != "-shared"] + ["-E", cpp])
    version = subprocess.check_output(["clang++", "--version"])
    code = sha256(repr((flags, extra)).encode() + version + machine + inputs).hexdigest()[:24]
    folder = WORK / "build"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (cpp.stem + "-" + code + ".so")
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([*flags, cpp, *extra, "-o", tmp], check=True)
        tmp.replace(path)
    return ct.CDLL(str(path))
