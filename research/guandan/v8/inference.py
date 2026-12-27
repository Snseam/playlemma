"""Local extension compilation and typed interfaces for independent research."""
import ctypes as c
import hashlib
import os
import subprocess
from functools import cache
from .native import BASE, CACHE, digest, ptr, integer

@cache
def build(source):
    files=(source,'cards.hpp','policy.hpp','belief.hpp')
    if source in ('search.cpp','counter.cpp'):
        files+=('counter.hpp',)
    if source=='search.cpp':
        files+=('value.hpp',)
    key=hashlib.sha256(''.join(digest(BASE/name) for name in files).encode()).hexdigest()[:16]
    dest=CACHE/f'{key}.so'
    CACHE.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        tmp=CACHE/f'{key}.{os.getpid()}.so'
        subprocess.run(['clang++','-std=c++20','-O3','-march=native','-Wall','-Wextra',
                        '-fPIC','-shared',str(BASE/source),'-o',str(tmp)],check=True)
        tmp.replace(dest)
    return c.CDLL(str(dest))
