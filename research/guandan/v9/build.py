"""Build local C++20 components separately by source digest."""
import ctypes as ct
from functools import cache
from hashlib import file_digest, sha256
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
CACHE = BASE.parent / 'cache/v9'
BENCH = ROOT / 'benchmarks/guandan/v9'
PARENT = BENCH.parent / 'v8/a1'
PTR, INT = ct.c_void_p, ct.c_int

def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()

def sources(name):
    deps = ['../v8/'+x for x in ('cards.hpp','policy.hpp','belief.hpp','counter.hpp','value.hpp')]
    if name == 'teacher':
        deps.append('../v8/search.cpp')
    else:
        deps.append('features.hpp')
    return {p: digest(BASE/p) for p in [*deps,'records.hpp',name+'.cpp']}

@cache
def library(name):
    fingerprint = sha256(repr(sources(name)).encode()).hexdigest()[:18]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/f'{name}-{fingerprint}.so'
    if not path.exists():
        tmp = path.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['clang++','-std=c++20','-O3','-march=native','-Wall','-Wextra',
                        '-fPIC','-shared',str(BASE/(name+'.cpp')),'-o',str(tmp)],check=True)
        tmp.replace(path)
    return ct.CDLL(str(path))

