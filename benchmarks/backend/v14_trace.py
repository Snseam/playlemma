"""Observe the real V14 search in a single-process audit, outside all timed trials."""

from collections import Counter
from hashlib import sha256
from math import fsum, isfinite, sqrt
from unittest.mock import patch

import numpy as np
from challenge.student import convert, information, pack
from pp45.belief import sample_hands
from pp45.engine import DECK
from v14 import focused, packed, player

from benchmarks.backend.doudizhu import bits, require
from benchmarks.backend.v14_support import verify_exact


def fields(move):
    return move.cards, move.kind, move.rank, move.n, move.k


def decision(values, weights, prior, worlds):
    """Recalculate the sampled decision and guard using scalar sums."""
    n = len(weights)
    mass = fsum(weights)
    means = [
        b + fsum(a * w for a, w in zip(row, weights, strict=True)) / mass
        for b, row in zip(prior, values, strict=True)
    ]
    k = max(range(len(means)), key=means.__getitem__)
    if n == worlds:
        return k, False
    for j, row in enumerate(values):
        if j == k:
            continue
        diff = [(a - b) * w for a, b, w in zip(values[k], row, weights, strict=True)]
        mean = fsum(diff) / n
        se = sqrt(fsum((d - mean) ** 2 for d in diff) * (1 - n / worlds)) / mass
        if means[k] - means[j] <= 4.5 * se + 0.04:
            return k, False
    return k, True


class Trace:
    def __init__(self, actor, case):
        self.actor, self.packed = actor, case == "dev6-packed"
        self.counts = Counter()
        self.digests = {
            k: sha256() for k in ("root", "worlds", "matrices", "posterior", "branches")
        }

    def add(self, name, *values):
        self.digests[name].update(repr((self.counts["steps"], *values)).encode())

    def begin(self):
        self.counts["steps"] += 1
        self.view = self.q = self.ids = self.shortcut = self.logits = None
        self.worlds = ()
        self.widths = []
        self.values = []
        self.before = self.actor.counts.copy()

    def bind(self, stack):
        def hook(obj, name, check):
            original = getattr(obj, name)

            def call(*args):
                out = original(*args)
                check(out, *args)
                return out

            stack.enter_context(patch.object(obj, name, call))

        def shortcut(branch):
            def check(result, v, *_):
                if result is not None:
                    self.shortcut = branch, result

            return check

        def posterior(label):
            def check(y, x):
                require(
                    len(x) == len(y) == len(self.worlds)
                    and np.isfinite(x).all()
                    and np.isfinite(y).all(),
                    "posterior",
                )
                self.add(
                    "posterior", label, x.shape, x.dtype.str, x.tobytes(), y.dtype.str, y.tobytes()
                )
                if label == "old":
                    self.logits = y.copy()

            return check

        for module in (player, focused, packed):
            hook(module, "finish", shortcut("finish"))
            hook(module, "shortlist", self.shortlist)
        hook(player, "single", shortcut("single"))
        hook(self.actor.root, "infer", self.infer)
        hook(player, "sample_hands", self.sample)
        hook(packed, "packed_hands", self.sample_packed)
        hook(focused, "exact", self.exact)
        hook(self.actor.old, "logits", posterior("old"))
        hook(self.actor.post, "logits", posterior("late"))
        hook(self.actor.roller.lib, "fast11_evaluate", self.matrix)

    def infer(self, out, v, hands, top):
        q = out[0]
        require(
            self.view is None
            and hands == ()
            and top == 0
            and len(q) == len(v.actions)
            and all(map(isfinite, q)),
            "root scores",
        )
        self.view, self.q = v, tuple(q)
        self.counts["calls"] += 1
        self.counts["scores"] += len(q)

    def shortlist(self, ids, v, q, top, cut, div):
        require(
            v is self.view
            and self.ids is None
            and bits(q) == bits(self.q)
            and (top, cut, div) == (6, 0.205, 0),
            "shortlist input",
        )
        floor = max(q) - 0.205
        expected = sorted(
            (i for i, x in enumerate(q) if x >= floor), key=q.__getitem__, reverse=True
        )[:6]
        require(ids == expected and all(type(i) is int for i in ids), "shortlist order")
        self.ids = tuple(ids)
        self.add("root", bits(q), self.ids)

    def sample(self, hands, hand, n, history, seat, limit):
        v = self.view
        require(
            not self.packed and (hand, n, history, seat) == (v.hand, v.opp_n, v.history, v.seat),
            "tuple input",
        )
        self.check_samples(tuple(map(pack, hands)), v, limit)

    def sample_packed(self, hands, v, limit):
        require(
            self.packed and hands is not None and hands.dtype == np.uint64 and hands.ndim == 1,
            "packed input",
        )
        self.check_samples(tuple(map(int, hands)), v, limit)

    def check_samples(self, worlds, v, limit):
        require(
            v is self.view
            and v.opp_n > 3
            and limit == (576 if not v.history or v.opp_n <= 6 else 544),
            "sample count",
        )
        ref = sample_hands(v.hand, v.opp_n, v.history, v.seat, limit)
        require(not self.worlds and worlds and worlds == tuple(map(pack, ref)), "sample order")
        self.worlds = worlds
        self.counts["sample_worlds"] += len(worlds)
        self.add("worlds", limit, worlds)

    def exact(self, out, v):
        hands, counts = out
        require(v is self.view and not self.worlds, "exact view")
        verify_exact(v, hands, counts)
        self.worlds = tuple(map(pack, hands))
        self.counts["exact_worlds"] += len(hands)
        self.counts["copies"] += int(sum(counts))
        self.add("worlds", self.worlds, bits(counts))

    def matrix(self, ok, hand, pool, enemy, target, info, actions, na, hands, nw, points, signs):
        v = self.view
        offset = sum(self.widths)
        require(
            ok == 1 and 1 < na == len(self.ids) <= 6 and 0 < nw <= len(self.worlds) - offset,
            "matrix extent",
        )
        require(
            hand == pack(v.hand)
            and pool == pack(DECK) - hand - sum(pack(m.cards) for _, m in v.history)
            and enemy == v.opp_n
            and fields(target) == fields(convert(v.target))
            and list(info) == information(v),
            "matrix position",
        )
        require(
            all(fields(actions[j]) == fields(convert(v.actions[i])) for j, i in enumerate(self.ids))
            and tuple(hands[:nw]) == self.worlds[offset : offset + nw],
            "matrix order",
        )
        p, s = points[: na * nw], signs[: na * nw]
        require(all(x in (-1, 1) for x in s) and all(abs(x) <= 110 for x in p), "matrix output")
        self.add("matrices", na, nw, p, s)
        self.widths.append(nw)
        if enemy > 3:
            self.counts["sample_cells"] += na * nw
            if not self.values:
                self.values = [[] for _ in self.ids]
            bonus = 2.0 if v.history else 1.8
            for j, row in enumerate(self.values):
                row.extend(p[t] + bonus * s[t] for t in range(j * nw, (j + 1) * nw))
        else:
            self.counts["exact_cells"] += na * nw

    def sampled(self, v, i, stopped):
        n = len(self.worlds)
        require((v.opp_n < 15) == (self.logits is not None), "old posterior")
        weights = [1.0] * n
        if self.logits is not None:
            z = self.logits
            u = np.exp((0.88 if v.opp_n <= 6 else 0.8) * (z - z.max()))
            weights = (0.88 * u / u.mean() + 0.12).tolist()
        scale = 6.0 if not v.history else 2.0 if v.opp_n <= 6 else 4.5
        prior = [self.q[k] * scale for k in self.ids]
        head = min(n, 192)
        k, stop = decision([row[:head] for row in self.values], weights[:head], prior, n)
        widths = [head]
        if not stop and head < n:
            widths.append(n - head)
            require(self.widths == widths, "incomplete second matrix")
            k, _ = decision(self.values, weights, prior, n)
        require(
            self.widths == widths and stopped == int(stop) and i == self.ids[k],
            "stop or sampled selection",
        )
        return "stop" if stop else "full"

    def complete(self, v, i):
        delta = self.actor.counts["rollouts"] - self.before["rollouts"]
        stopped = self.actor.counts["stop"] - self.before["stop"]
        if self.view is None:
            branch, choice = ("forced", 0) if len(v.actions) == 1 else self.shortcut
            require(choice == i and not self.widths, "shortcut")
        else:
            require(self.view is v and self.shortcut is None and i in self.ids, "V14 choice")
            if len(self.ids) == 1:
                require(not self.worlds and not self.widths, "unique")
                branch = "unique"
            elif v.opp_n in (2, 3):
                require(self.widths == [len(self.worlds)], "exact matrix")
                branch = "exact"
            else:
                branch = self.sampled(v, i, stopped)
        # Focus.evaluate bypasses the Agent.run counter in exact endings.
        cells = sum(self.widths) * len(self.ids or ()) if branch in ("stop", "full") else 0
        require(delta == cells and stopped == int(branch == "stop"), "V14 counters")
        self.counts[branch] += 1
        self.add("branches", branch, i, self.widths)

    def snapshot(self):
        return {
            "counts": dict(self.counts),
            "sha256": {k: h.hexdigest() for k, h in self.digests.items()},
        }
