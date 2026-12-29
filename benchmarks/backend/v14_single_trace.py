"""Extra V14 observation when the one-card ending solver returns no answer."""

from math import exp, fsum
from unittest.mock import patch

from challenge.student import pack

from benchmarks.backend.doudizhu import require
from benchmarks.backend.v14_support import _support
from benchmarks.backend.v14_trace import Trace


class SearchTrace(Trace):
    def begin(self):
        super().begin()
        self.one_weights = None

    def bind(self, stack):
        super().bind(stack)
        a = self.actor
        score = a.post.logits

        def logits(x):
            y = score(x)
            if self.view.opp_n == 1:
                require(
                    self.one_weights is None
                    and self.logits is None
                    and (a.power, a.mix, a.prior, a.small, a.penalty) == (1, 0.02, 1, 2.5, 0),
                    "one-card posterior",
                )
                # Each column already represents a physical card. Its prior mass
                # is one, even if other columns encode the same rank.
                top = float(max(y))
                mass = [exp(float(z) - top) for z in y]
                total = fsum(mass)
                self.one_weights = [0.98 * u / total + 0.02 / len(y) for u in mass]
            return y

        stack.enter_context(patch.object(a.post, "logits", logits))

    def sample(self, hands, hand, n, history, seat, limit):
        if n != 1:
            return super().sample(hands, hand, n, history, seat, limit)
        v = self.view
        require(
            (hand, n, history, seat) == (v.hand, v.opp_n, v.history, v.seat)
            and not self.worlds
            and limit == 192
            and 1 <= len(hands) <= 16,
            "one-card input",
        )
        deck = tuple(cards for cards, copies in _support(v) for _ in range(copies))
        require(deck == hands, "one-card physical order")
        self.worlds = tuple(pack(h) for h in deck)
        self.counts["singleton_worlds"] += len(deck)
        self.add("worlds", limit, self.worlds)

    def check_samples(self, worlds, v, limit):
        super().check_samples(worlds, v, limit)
        require(len(worlds) == limit, "short sample outside trial")

    def matrix(self, ok, hand, pool, enemy, target, info, actions, na, hands, nw, points, signs):
        super().matrix(ok, hand, pool, enemy, target, info, actions, na, hands, nw, points, signs)
        if enemy == 1:
            require(self.one_weights and len(self.one_weights) == nw, "one-card columns")
            self.counts["exact_cells"] -= na * nw
            self.counts["singleton_cells"] += na * nw
            for row, index in enumerate(self.ids):
                offset = row * nw
                self.values.append(
                    self.q[index]
                    + fsum(
                        w * (points[offset + j] + 2.5 * signs[offset + j])
                        for j, w in enumerate(self.one_weights)
                    )
                )

    def complete(self, v, i):
        if v.opp_n != 1 or self.view is None or len(self.ids) == 1:
            return super().complete(v, i)
        count = len(self.worlds)
        require(
            self.view is v
            and self.shortcut is None
            and self.logits is None
            and self.widths == [count]
            and len(self.values) == len(self.ids)
            and i == self.ids[self.values.index(max(self.values))]
            and self.actor.counts["rollouts"] - self.before["rollouts"] == count * len(self.ids)
            and self.actor.counts["stop"] == self.before["stop"],
            "one-card evaluation",
        )
        self.counts["singleton_search"] += 1
        self.add("branches", "singleton_search", i, self.widths)
