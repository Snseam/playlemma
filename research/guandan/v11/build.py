"""C++20 extension builder and pinned asset helpers for GD108 V11."""
import ctypes as ct
from functools import cache
from hashlib import file_digest, sha256
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
BENCH = ROOT / "benchmarks/guandan/v11"
CACHE = BASE.parent / "cache/v11"
V9 = BENCH.parent / "v9"
V10 = BENCH.parent / "v10"
PTR = ct.c_void_p
INT = ct.c_int


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def v9_prior() -> bytes:
    data = (V9 / "policy.bin").read_bytes() + (V9 / "s2/net-11.bin").read_bytes()
    if len(data) != 624644:
        raise ValueError("invalid V9 parameters")
    return data


def v10_weights() -> bytes:
    data = (V10 / "one/network.bin").read_bytes() + (V10 / "two/network.bin").read_bytes()
    if len(data) != 701104:
        raise ValueError("invalid V10 parameters")
    return data


def sources(stage: str) -> dict[str, str]:
    names = ["../v8/" + n + ".hpp" for n in ("cards", "policy", "belief", "counter", "value")]
    names += ["../v9/" + n for n in ("student.cpp", "features.hpp", "records.hpp")]
    names += ["../v10/" + n for n in ("shared.hpp", "encode.hpp", "player.cpp")]
    names += ["core.hpp", "endgame.hpp", "wide_v10.hpp", stage + ".cpp"]
    if (BASE / "net.hpp").is_file() and stage in ("search", "teacher", "player_v2", "profile", "collect_cf", "final_engine", "distill_core"):
        names.append("net.hpp")
    if (BASE / "corenet.hpp").is_file() and stage in ("collect_cf", "final_engine", "distill_core"):
        names.append("corenet.hpp")
    if stage == "teacher":
        names.append("player_v2.cpp")
    if stage == "profile":
        names.append("search.cpp")
    return {name: digest(BASE / name) for name in names if (BASE / name).is_file()}


@cache
def build(stage: str):
    CACHE.mkdir(exist_ok=True, parents=True)
    key = sha256(repr(sources(stage)).encode()).hexdigest()[:18]
    path = CACHE / f"{stage}-{key}.so"
    if not path.is_file():
        temp = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "clang++", "-std=c++20", "-O3", "-fPIC", "-shared", "-march=native",
                "-Wall", "-Wextra", str(BASE / (stage + ".cpp")), "-o", str(temp),
            ],
            check=True,
        )
        temp.replace(path)
    return ct.CDLL(str(path))
