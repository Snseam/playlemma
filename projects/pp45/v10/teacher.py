"""Single-thread Accelerate inference for AxisTeacher state_dict NPZ files.

Only NumPy and the macOS C++ compiler are required. Importing this module does
not import PyTorch or access remote services. Inputs carry no hidden hands.
"""
from __future__ import annotations

import ctypes as C
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
FLOAT = C.POINTER(C.c_float)


def shapes():
    """Exact unprefixed TransformerPolicy state_dict schema."""
    result = {"rank_pos": (14, 192), "time_pos": (33, 192), "history_summary": (192,)}
    def linear(name, width, out):
        result[name + ".weight"] = (out, width)
        result[name + ".bias"] = (out,)
    for name, width in (("rank_in", 16), ("global_in", 32), ("history_in", 64)):
        linear(name, width, 192)
    for b in range(4):
        prefix = f"blocks.{b}"
        for axis in ("rank", "time"):
            for suffix in ("weight", "bias"):
                result[f"{prefix}.{axis}_norm.{suffix}"] = (192,)
            for projection in ("query", "key", "value"):
                linear(f"{prefix}.{axis}_attn.{projection}", 192, 128)
            linear(f"{prefix}.{axis}_attn.out", 128, 192)
        for suffix in ("weight", "bias"):
            result[f"{prefix}.ff_norm.{suffix}"] = (192,)
        linear(prefix + ".ff.gate", 192, 384)
        linear(prefix + ".ff.up", 192, 384)
        linear(prefix + ".ff.down", 384, 192)
    for name, width, out in (("state_in", 576, 256), ("state_blocks.0.fc1", 256, 256),
            ("state_blocks.0.fc2", 256, 256), ("state_out", 256, 64),
            ("action_in", 128, 64), ("action_out", 64, 64),
            ("joint_in", 192, 32), ("joint_out", 32, 3)):
        linear(name, width, out)
    return result


def build() -> Path:
    """Compile the local single-thread CPU runtime and return its library path."""
    if platform.system() != "Darwin":
        raise RuntimeError("The native teacher currently requires macOS 15+ with Accelerate")
    compiler = shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("clang++ from Apple Command Line Tools is required")
    CACHE.mkdir(exist_ok=True)
    source = ROOT / "teacher.cpp"
    target = CACHE / "teacher.so"
    newest = max(source.stat().st_mtime_ns, Path(__file__).stat().st_mtime_ns)
    if target.exists() and target.stat().st_mtime_ns >= newest:
        return target
    temporary = CACHE / ("teacher-" + str(os.getpid()) + ".so")
    try:
        subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off",
                        "-DACCELERATE_NEW_LAPACK", "-mmacosx-version-min=15.0", "-shared", "-fPIC",
                        str(source), "-framework", "Accelerate", "-o", str(temporary)], check=True)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _array(value, dimensions, label):
    a = np.ascontiguousarray(value, dtype=np.float32)
    if a.ndim != len(dimensions) or any(n is not None and a.shape[i] != n
                                      for i, n in enumerate(dimensions)):
        raise ValueError(f"{label} must have shape {dimensions}, received {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(label + " contains non-finite values")
    return a


class Native:
    """Load a named checkpoint and predict raw three-column action outputs."""
    def __init__(self, name: str, path):
        self._handle = None
        self.name = str(name)
        self.path = Path(path).resolve()
        self.sha256 = sha256(self.path.read_bytes()).hexdigest()
        self.lib = C.CDLL(str(build()))
        self.lib.teacher_create.argtypes = [C.POINTER(C.c_char_p), C.POINTER(FLOAT),
                                           C.POINTER(C.c_int64), C.c_int]
        self.lib.teacher_create.restype = C.c_void_p
        self.lib.teacher_predict.argtypes = [C.c_void_p, FLOAT, FLOAT, C.c_int,
                                            FLOAT, FLOAT, C.c_int, FLOAT]
        self.lib.teacher_predict.restype = C.c_int
        self.lib.teacher_destroy.argtypes = [C.c_void_p]
        self.lib.teacher_destroy.restype = None
        self.lib.teacher_error.argtypes = []
        self.lib.teacher_error.restype = C.c_char_p
        with np.load(self.path, allow_pickle=False) as archive:
            values = {key: np.ascontiguousarray(archive[key], dtype=np.float32)
                      for key in archive.files}
        expected = shapes()
        if values.keys() != expected.keys():
            raise ValueError("Checkpoint schema differs. Missing " + str(sorted(expected.keys() - values.keys()))
                             + ", unexpected " + str(sorted(values.keys() - expected.keys())))
        for key, value in values.items():
            if value.shape != expected[key]:
                raise ValueError(f"Wrong checkpoint shape for {key}. Expected {expected[key]}, received {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError("Non-finite checkpoint tensor " + key)
        keys = sorted(values)
        names = (C.c_char_p * len(keys))(*(key.encode() for key in keys))
        pointers = (FLOAT * len(keys))(*(values[key].ctypes.data_as(FLOAT) for key in keys))
        sizes = (C.c_int64 * len(keys))(*(values[key].size for key in keys))
        self._handle = self.lib.teacher_create(names, pointers, sizes, len(keys))
        if not self._handle:
            raise ValueError(self._error())

    def _error(self):
        message = self.lib.teacher_error()
        return message.decode("utf-8", errors="replace") if message else "Native teacher failed"

    def __call__(self, ranks, history, global_x, actions):
        if not self._handle:
            raise RuntimeError("Native teacher is closed")
        r = _array(ranks, (13, 16), "ranks")
        h = _array(history, (None, 64), "history")
        g = _array(global_x, (32,), "global_x")
        a = _array(actions, (None, 128), "actions")
        if len(h) > 32:
            raise ValueError("history supports at most 32 events, ordered oldest to newest")
        output = np.empty((len(a), 3), dtype=np.float32)
        status = self.lib.teacher_predict(self._handle, r.ctypes.data_as(FLOAT),
                    h.ctypes.data_as(FLOAT), len(h), g.ctypes.data_as(FLOAT),
                    a.ctypes.data_as(FLOAT), len(a), output.ctypes.data_as(FLOAT))
        if status:
            raise RuntimeError(self._error())
        if not np.isfinite(output).all():
            raise ArithmeticError("Native teacher returned non-finite predictions")
        return output

    def close(self):
        if self._handle:
            self.lib.teacher_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()


if __name__ == "__main__":
    print(build())
