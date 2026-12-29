"""Standard-library checks for the V4 adapter, without a native installation."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

from benchmarks.backend import guandan as trial
from engines.guandan import policy, structure
from projects.guandan.game import deal


def position(step, seed=84400001, level=2):
    state = deal(seed, level)
    for _ in range(step - 1):
        state = state.play(policy.choose(state.observe()))
    return state


class SumCPU:
    """Record exactly what crosses the boundary, using unit-weight integer sums."""

    def __init__(self, **overrides):
        self.calls = []
        self.overrides = overrides

    def solve(self, actions, weights, rows):
        self.calls.append((actions, weights, rows))
        scores = tuple(map(sum, rows))
        index = scores.index(max(scores))
        result = {
            "numerators": scores,
            "denominator": sum(weights),
            "index": index,
            "action": actions[index],
        }
        return SimpleNamespace(**(result | self.overrides))


class SamplingTests(unittest.TestCase):
    def test_common_worlds_and_original_shortlist_order(self):
        state = position(60)
        obs = state.observe()
        cpu = SumCPU()
        action, comparison = trial.decide(obs, cpu=cpu)
        self.assertEqual((action, comparison), (structure.choose(obs), structure.compare(obs)))
        self.assertEqual(tuple(comparison.values), (1, 6, 5))
        self.assertEqual(action, 5)
        self.assertLess(len(comparison.values), len(obs.moves))
        (request,) = cpu.calls
        worlds = list(structure._worlds(obs, 10))
        expected = [
            [structure._finish(world.play(i), obs.seat, "net") for world in worlds] for i in (1, 6, 5)
        ]
        self.assertEqual(request, (("1", "6", "5"), (1,) * 10, expected))

        # Exchange unseen cards without changing either seat's public count.
        hands = [list(hand) for hand in state.hands]
        hands[1][0], hands[2][0] = hands[2][0], hands[1][0]
        alternate = replace(state, hands=tuple(tuple(sorted(hand)) for hand in hands))
        self.assertNotEqual(alternate, state)
        other = alternate.observe()
        self.assertEqual(other, obs)
        self.assertEqual(trial.decide(other, cpu=cpu), (action, comparison))
        self.assertEqual(cpu.calls[1], request)

    def test_partial_and_full_ties_on_both_objectives(self):
        for step, goal, best in ((61, "net", (2, 1)), (62, "net", (3, 0, 2)), (60, "win", (1, 6, 5))):
            with self.subTest(step=step, goal=goal):
                obs = position(step).observe()
                action, result = trial.decide(obs, goal, SumCPU())
                self.assertEqual(result, structure.compare(obs, goal))
                self.assertEqual(result.best, best)
                self.assertEqual(action, best[0])
                self.assertEqual(trial.decide(obs, goal), (action, None))

    def test_non_sample_routes_never_call_backend(self):
        cpu = SumCPU()
        for state, goal in (
            (position(1), "net"),
            (position(66), "net"),
            (position(76), "win"),
            (position(79, 84570002, 3), "net"),
            (position(74, 84570117, 14), "net"),
        ):
            obs = state.observe()
            self.assertEqual(trial.decide(obs, goal, cpu), (structure.choose(obs, goal), None))
        self.assertEqual(cpu.calls, [])

    def test_bad_results_including_wrong_non_winner_cannot_pass(self):
        state = position(61)
        obs = state.observe()
        for cpu in (
            SumCPU(denominator=9),
            SumCPU(numerators=(18, 17)),
            SumCPU(index=2, action="1"),
            SumCPU(action="0"),
        ):
            with self.assertRaises(ValueError):
                trial.decide(obs, cpu=cpu)
        wrong = trial._step(state, "net", SumCPU(numerators=(18, 16, 18)))
        original = trial._step(state, "net", None)
        with self.assertRaisesRegex(ValueError, "scores"):
            trial._check(wrong, structure.compare(obs), original, "84400001/61/net")


if __name__ == "__main__":
    unittest.main()
