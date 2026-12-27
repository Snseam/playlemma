"""PP45 opening-only antithetic draws. All later decisions use frozen deep."""
import ctypes as C
import numpy as np
from challenge.student import pack, H, I
from compact.nine import finish
from compact.policy import Player
from pp45.engine import DECK
from pp45.player import View
from v11.policy import shortlist
from v12 import deep
from v12.accelerator import Fast
from v14.packed import packed_hands
from .opening import OPEN, weight


def validate(view):
    if (not isinstance(view, View) or view.history or view.target is not None
            or view.opp_n != 15 or len(view.hand) != 15 or view.bombs != (0, 0)):
        raise ValueError("Expected a public initial View")


def samples(view):
    """Each rank occupies three bits. No borrows occur as H is contained in the pool."""
    validate(view)
    base = packed_hands(view, 288)
    if base is None or len(base) != 288:
        raise ValueError("Incomplete opening sample")
    pool = np.uint64(pack(DECK) - pack(view.hand))
    return np.concatenate((base, pool-base))


class Paired:
    def __init__(self):
        self.root = Player(weight("root", "sha256"))
        self.roller = Fast()
        self.params = (C.c_float*27265).from_buffer_copy(weight("roller", "roller_sha").read_bytes())

    def opening(self, view):
        validate(view)
        direct = finish(view, True)
        if direct is not None:
            return dict(action=direct, ids=[direct], rollouts=0)
        q = self.root.infer(view, (), 0)[0]
        ids = shortlist(view, q, OPEN["top"], OPEN["cut"], 0)
        if len(ids) == 1:
            return dict(action=ids[0], ids=ids, rollouts=0)
        h = samples(view)
        _, hand, pool, target, info, actions = self.roller._args(view, ids)
        lib = self.roller.lib
        if not lib.fast11_init(self.params, len(self.params)):
            raise ValueError("e11 initialization failed")
        rows = np.empty((2, len(ids), len(h)), dtype=np.int32)
        if not lib.fast11_evaluate(hand, pool, view.opp_n, target, info, actions, len(ids),
                h.ctypes.data_as(C.POINTER(H)), len(h),
                *(m.ctypes.data_as(C.POINTER(I)) for m in rows)):
            raise ArithmeticError("Invalid continuation")
        net, signs = rows.sum(axis=2).tolist()
        def key(j):
            return (net[j] + OPEN["bonus"]*signs[j])/len(h) + OPEN["prior"]*q[ids[j]], q[ids[j]]
        chosen = ids[max(range(len(ids)), key=key)]
        return dict(action=chosen, ids=ids, rollouts=len(ids)*len(h), net=net, signs=signs)

    def __call__(self, view):
        if not isinstance(view, View):
            raise ValueError("Public View required")
        return deep.choose(view) if view.history else self.opening(view)["action"]
