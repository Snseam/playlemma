"""C++ response-tree wrapper for the released leaf policy."""

from functools import cache
import ctypes as ct
import numpy as np

from .native import P, INT, U, library


@cache
def leaves():
    from . import check
    from v12.deep import ROOT, spec

    lib = library("contingent.cpp")
    lib.fast11_init.argtypes = [P, INT]
    lib.conditional_pp.argtypes = [U, U, INT, P, P, P, INT, P, INT, P, INT, P, P]
    data = (ROOT / spec()["matches"][0]["first"]["roller"]).read_bytes()
    check(lib.fast11_init(data, len(data) // 4) == 1, "continuation weights")
    return lib


def evaluate(v, ids, hh, w, depth):
    from . import check
    from v12.accelerator import Fast
    from challenge.student import H, pack

    _, hand, pool, target, info, acts = Fast._args(v, ids)
    worlds = (H * len(hh))(*map(pack, hh))
    weights = np.ascontiguousarray(w, dtype=np.float64)
    check(weights.shape == (len(hh),), "weight shape")
    out = np.empty((len(ids), 2), dtype=np.float64)
    stats = (INT * 2)()
    rc = leaves().conditional_pp(
        hand,
        pool,
        v.opp_n,
        ct.byref(target),
        info,
        acts,
        len(ids),
        worlds,
        len(hh),
        weights.ctypes.data,
        depth,
        out.ctypes.data,
        stats,
    )
    check(rc == len(ids) and np.isfinite(out).all(), f"conditional search failed {rc}")
    return out, tuple(stats)
