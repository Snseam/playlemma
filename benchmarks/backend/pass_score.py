"""Offline weighted returns for v4plain. Keep the rollout and all search rules."""

import math
from functools import lru_cache

from phase2 import stronger
from pp45.engine import PASS, legal, remove


class PassScore:
    """A pair of ordered binary64 dots for each nonterminal action."""

    def __init__(self, factory):
        self.original = stronger._scored
        self.model = lru_cache(maxsize=64)(factory) if factory is not None else None
        self.calls = self.fallbacks = 0

    def __call__(self, hand, move, samples):
        if self.model is None:
            self.fallbacks += 1
            return self.original(hand, move, samples)
        rest = remove(hand, move.cards)
        all_values, pass_values, passed = [], [], []
        for h, w, style in samples:
            value = -stronger._rollout(h, rest, move, style)
            all_values.append(value)
            if legal(h, len(rest), move) == (PASS,):
                pass_values.append(value)
                passed.append((h, w, style))
            else:
                pass_values.append(0)
        # A follow-up uses the original weights of the surviving samples.
        # Their sum can be less than one. Never renormalize or reorder.
        weights = tuple(w for _, w, _ in samples)
        try:
            op = self.model(weights)
            total, part = op.predict((all_values, pass_values))
            if not all(type(v) is float and math.isfinite(v) for v in (total, part)):
                raise ValueError("invalid weighted return")
        except (ArithmeticError, MemoryError, OSError, RuntimeError, TypeError, ValueError):
            self.fallbacks += 1
            return self.original(hand, move, samples)
        self.calls += 1
        return total, move, part, passed
