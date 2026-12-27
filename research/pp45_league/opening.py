"""First move only. Caller supplies a public View, never a deal seed or a State."""
import ctypes as C
from hashlib import sha256

from compact.nine import finish
from compact.policy import Player
from gpu.sample_fast import sample_hands
from pp45.player import View
from v11.policy import shortlist
from v12 import deep
from v12.accelerator import Fast

PILOT, KEEP, WIDTH = 144, 4, 12
CFG = deep.spec()["matches"][0]["first"]
OPEN = CFG["alt"]["open"]


def weight(name, checksum):
    path = deep.ROOT / CFG[name]
    if sha256(path.read_bytes()).hexdigest() != CFG[checksum]:
        raise ValueError(f"Wrong frozen {name}")
    return path


def rank(ids, rows, q, n):
    def key(i):
        points, signs = rows[i]
        return (points + OPEN["bonus"] * signs) / n + OPEN["prior"] * q[i], q[i], -i
    return sorted(ids, key=key, reverse=True)


class Race:
    """Single-threaded, like the frozen native policies. IDs are referee indices."""
    def __init__(self):
        self.root = Player(weight("root", "sha256"))
        self.roller = Fast()
        self.params = (C.c_float * 27265).from_buffer_copy(weight("roller", "roller_sha").read_bytes())

    def opening(self, view):
        if not isinstance(view, View) or view.history or view.opp_n != 15 or len(view.hand) != 15:
            raise ValueError("PP45 public opening required")
        direct = finish(view, True)
        if direct is not None:
            return dict(action=direct, ids=[direct], finalists=[direct], rollouts=0)
        q = self.root.infer(view, (), 0)[0]
        base = shortlist(view, q, OPEN["top"], OPEN["cut"], 0)
        if len(base) == 1:
            return dict(action=base[0], ids=base, finalists=base, rollouts=0)
        # Expand only when deep would actually evaluate the full six.
        expand = len(base) == OPEN["top"] and len(q) >= WIDTH
        ids = shortlist(view, q, WIDTH, 0, 0) if expand else base
        n = OPEN["n"]
        hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, n)
        if len(hands) != n:
            raise ValueError("Incomplete opening sample")
        if not self.roller.lib.fast11_init(self.params, len(self.params)):
            raise ValueError("Wrong continuation dimensions")

        def evaluate(actions, worlds):
            results = self.roller.evaluate(view, actions, worlds)
            return {i: (sum(a), sum(b)) for i, (a, b) in zip(actions, results, strict=True)}

        split = PILOT if expand else n
        totals = evaluate(ids, hands[:split])
        finalists = rank(ids, totals, q, split)[:KEEP] if expand else ids
        initial = [list(totals[i]) for i in ids]
        if expand:
            for i, (a, b) in evaluate(finalists, hands[split:]).items():
                x, y = totals[i]
                totals[i] = x + a, y + b
        count = len(ids) * split + len(finalists) * (n - split)
        if count != len(base) * n:
            raise AssertionError("Opening rollout budget changed")
        return dict(action=rank(finalists, totals, q, n)[0], ids=ids, finalists=finalists,
                    rollouts=count, initial=initial, final=[list(totals[i]) for i in finalists],
                    prior=[q[i] for i in ids])

    def __call__(self, view):
        if not isinstance(view, View):
            raise ValueError("Public View required")
        return deep.choose(view) if view.history else self.opening(view)["action"]
