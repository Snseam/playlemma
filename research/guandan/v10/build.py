"""CPU extension builds and immutable input identities."""
import ctypes as ct
from functools import cache
from hashlib import sha256, file_digest
import os
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
BENCH=ROOT/'benchmarks/guandan/v10'
CACHE=BASE.parent/'cache/v10'
V9=BENCH.parent/'v9'
PARENTS=(V9/'policy.bin',V9/'s2/net-11.bin')
PTR=ct.c_void_p
INT=ct.c_int

def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def prior():
    data=b''.join(p.read_bytes() for p in PARENTS)
    if len(data)!=624644:
        raise ValueError("invalid V9 parameters")
    return data

def sources(stage):
    names=['../v8/'+n+'.hpp' for n in ('cards','policy','belief','counter','value')]
    names+=['../v9/'+n for n in ('student.cpp','features.hpp','records.hpp')]
    names+=['shared.hpp',stage+'.cpp']
    if stage in ('collect','extract'):names.append('sample.hpp')
    if stage!='collect':names.append('encode.hpp')
    return {name:digest(BASE/name) for name in names}

@cache
def build(stage):
    CACHE.mkdir(exist_ok=True,parents=True)
    key=sha256(repr(sources(stage)).encode()).hexdigest()[:18]
    path=CACHE/f'{stage}-{key}.so'
    if not path.is_file():
        temp=path.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['clang++','-std=c++20','-O3','-fPIC','-shared','-march=native',
                        '-Wall','-Wextra',str(BASE/(stage+'.cpp')),'-o',str(temp)],check=True)
        temp.replace(path)
    return ct.CDLL(str(path))
