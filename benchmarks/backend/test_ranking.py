import unittest
from dataclasses import dataclass

from benchmarks.backend.ranking import ADDITIONAL, TRIALS, additional, compare, select
from benchmarks.backend.uniform import Uniform


@dataclass(frozen=True)
class Result:
    index: int
    action: str
    numerators: tuple
    denominator: int


class Control:
    def uniform(self, actions, worlds, *, channels):
        self.names = actions
        self.width = worlds
        self.channels = channels
        return self

    def run_payoff(self, data):
        n = len(self.names) * self.width
        results = []
        for i in range(self.channels):
            sums = tuple(
                sum(data[j : j + self.width]) for j in range(i * n, (i + 1) * n, self.width)
            )
            index = sums.index(max(sums))
            results.append(Result(index, self.names[index], sums, self.width))
        return results


class TestRanking(unittest.TestCase):
    def test_legal_views_all_versions(self):
        for name, profile in TRIALS:
            with self.subTest(profile=profile, game=name):
                # Create a fresh single-layout control for each distinct shape.
                class Factory:
                    def uniform(self, *args, **kwargs):
                        return Control().uniform(*args, **kwargs)

                self.assertGreater(
                    compare(Uniform(Factory()), name, profile, count=1)["native_calls"], 0
                )

    def test_goal_guard_and_auction_only(self):
        class Factory:
            def uniform(self, *args, **kwargs):
                return Control().uniform(*args, **kwargs)

        for key in ADDITIONAL:
            data = additional(Uniform(Factory()), key, count=1)
            self.assertGreater(data["native_calls"], 0)
            if key.startswith("doudizhu/"):
                self.assertLessEqual(data["native_calls"], 3)
                self.assertEqual(data["scope"], "bid_choice_only")

    def test_first_tie_and_rebinding(self):
        cpu = Uniform(Control())
        self.assertEqual(select(cpu, [1, 1]), 0)
        self.assertEqual(cpu.solve(["b", "a"], [1], [[0], [1]]).action, "a")
        self.assertEqual(cpu.solve(["a", "b"], [1], [[0], [1]]).action, "b")
        self.assertEqual(len(cpu.layouts), 1)

    def test_posterior_ragged_duplicate_and_overflow_rejected(self):
        cpu = Uniform(Control())
        for names, weights, rows in (
            (["a"], [0.5], [[1]]),
            (["a"], [True], [[1]]),
            (["a"], [1], [[1, 2]]),
            (["a", "a"], [1], [[0], [0]]),
        ):
            with self.assertRaises(ValueError):
                cpu.solve(names, weights, rows)
        with self.assertRaises(OverflowError):
            cpu.solve(["a"], [1], [[2**63]])
