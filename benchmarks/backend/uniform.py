"""Offline packing for replay producers with integer rows and unit weights only."""

from array import array
from dataclasses import replace
from itertools import chain


class Uniform:
    """Own a bounded set of layouts. Never reuse domain labels or results across calls."""

    def __init__(self, cpu):
        self.cpu = cpu
        self.layouts = {}

    def solve(self, actions, weights, rows):
        (result,) = self.solve_batch([(0, actions, weights, rows)])
        return result

    def solve_batch(self, requests):
        channels = len(requests)
        size, width = len(requests[0][1]), len(requests[0][2])
        rows = []
        for _, actions, weights, matrix in requests:
            if (
                len(actions) != size
                or len(set(actions)) != size
                or any(type(a) is not str or not a for a in actions)
                or len(weights) != width
                or any(type(x) is not int or x != 1 for x in weights)
                or len(matrix) != size
                or any(len(row) != width for row in matrix)
            ):
                raise ValueError("expected same shape and equal integer weights")
            rows.extend(matrix)
        key = size, width, channels
        if key not in self.layouts:
            if len(self.layouts) >= 64:
                self.layouts.clear()
            self.layouts[key] = self.cpu.uniform(tuple(map(str, range(size))), width, channels=channels)
        # Input is the original int32 rollout or integer settlement. array checks
        # int64 range during conversion. Do not send posterior-weighted rows here.
        data = array("q", chain.from_iterable(rows))
        answers = self.layouts[key].run_payoff(data)
        output = []
        for (_, names, _, _), result in zip(requests, answers, strict=True):
            if isinstance(result, Exception):
                raise result
            output.append(replace(result, action=names[result.index]))
        return output
