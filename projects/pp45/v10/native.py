"""V10 M/L float32 inference from a safe, plain state_dict NPZ archive.

Native('M'|'L', path)(ranks[13,16], history[T,64], global_x[32], actions[A,128])
returns an A by 3 float32 array of raw outputs. Torch is not imported.
"""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading

for _name in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
F = C.POINTER(C.c_float)


def build(backend=None, *, force=False):
    """Compile a local library. The default uses Accelerate on macOS."""
    backend = backend or ("accelerate" if platform.system() == "Darwin" else "scalar")
    if backend not in ("accelerate", "scalar"):
        raise ValueError("backend must be accelerate or scalar")
    if backend == "accelerate" and platform.system() != "Darwin":
        raise ValueError("Accelerate is available only on macOS")
    source = ROOT / "native.cpp"
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required")
    flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC"]
    if backend == "accelerate":
        flags += ["-DV10_ACCELERATE", "-framework", "Accelerate"]
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    key = sha256(source.read_bytes() + repr((compiler, version, flags)).encode()).hexdigest()[:16]
    CACHE.mkdir(exist_ok=True, parents=True)
    target = CACHE / f"native-{backend}-{key}.so"
    if force or not target.exists():
        fd, temporary = tempfile.mkstemp(prefix="native-build-", suffix=".so", dir=CACHE)
        os.close(fd)
        try:
            subprocess.run([compiler, *flags, str(source), "-o", temporary], check=True,
                           capture_output=True, text=True)
            os.replace(temporary, target)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Native compilation failed\n" + exc.stderr[-4000:]) from exc
        finally:
            Path(temporary).unlink(missing_ok=True)
    return target


@lru_cache(maxsize=4)
def _library(path):
    lib = C.CDLL(str(path))
    lib.v10_error.argtypes = []
    lib.v10_error.restype = C.c_char_p
    lib.v10_backend.argtypes = []
    lib.v10_backend.restype = C.c_char_p
    lib.v10_create.argtypes = [C.c_char_p, C.c_int, C.POINTER(C.c_char_p), C.POINTER(F),
                              C.POINTER(C.c_int), C.POINTER(C.c_int64)]
    lib.v10_create.restype = C.c_void_p
    lib.v10_destroy.argtypes = [C.c_void_p]
    lib.v10_destroy.restype = None
    lib.v10_forward.argtypes = [C.c_void_p, F, F, C.c_int, F, F, C.c_int, F]
    lib.v10_forward.restype = C.c_int
    return lib


class Native:
    def __init__(self, name, path, *, backend=None):
        self.name = str(name).upper()
        if self.name not in ("M", "L"):
            raise ValueError("Model name must be M or L")
        self.path = Path(path).resolve()
        self.library_path = build(backend)
        self.lib = _library(self.library_path)
        self.backend = self.lib.v10_backend().decode()
        self._handle = None
        self._lock = threading.Lock()
        with np.load(self.path, allow_pickle=False) as archive:
            names = sorted(archive.files)
            if len(names) != 34 or len(set(names)) != 34:
                raise ValueError("Expected exactly 34 unique state_dict tensors")
            arrays = []
            for key in names:
                raw = archive[key]
                if raw.dtype != np.dtype("float32") or not 1 <= raw.ndim <= 3:
                    raise ValueError("Expected float32 tensor " + key)
                if raw.size > 2000000 or not np.isfinite(raw).all():
                    raise ValueError("Invalid tensor " + key)
                arrays.append(np.ascontiguousarray(raw))
        shapes = (C.c_int64 * (len(names) * 3))()
        for i, a in enumerate(arrays):
            for j, size in enumerate(a.shape):
                shapes[3*i+j] = size
        self._handle = self.lib.v10_create(
            self.name.encode(), len(names), (C.c_char_p * len(names))(*(s.encode() for s in names)),
            (F * len(arrays))(*(a.ctypes.data_as(F) for a in arrays)),
            (C.c_int * len(arrays))(*(a.ndim for a in arrays)), shapes)
        if not self._handle:
            raise ValueError(self.lib.v10_error().decode())
        self.sha256 = sha256(self.path.read_bytes()).hexdigest()

    def close(self):
        with self._lock:
            if self._handle:
                self.lib.v10_destroy(self._handle)
                self._handle = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self.lib.v10_destroy(self._handle)

    def __call__(self, ranks, history, global_x, actions):
        arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in (ranks, history, global_x, actions)]
        ranks, history, global_x, actions = arrays
        if ranks.shape != (13, 16) or global_x.shape != (32,):
            raise ValueError("Expected ranks (13,16) and global_x (32,)")
        if history.ndim != 2 or history.shape[1] != 64 or actions.ndim != 2 or actions.shape[1] != 128:
            raise ValueError("Expected history (T,64) and actions (A,128)")
        if any(not np.isfinite(a).all() for a in arrays):
            raise ValueError("Nonfinite observation")
        if history.shape[0] > 2147483647 or actions.shape[0] > 2147483647:
            raise ValueError("Input is too large")
        output = np.empty((len(actions), 3), dtype=np.float32)
        with self._lock:
            if not self._handle:
                raise RuntimeError("Native model is closed")
            ok = self.lib.v10_forward(self._handle, ranks.ctypes.data_as(F), history.ctypes.data_as(F),
                                      len(history), global_x.ctypes.data_as(F), actions.ctypes.data_as(F),
                                      len(actions), output.ctypes.data_as(F))
            if not ok:
                raise RuntimeError(self.lib.v10_error().decode())
        return output


if __name__ == "__main__":
    print(build())
