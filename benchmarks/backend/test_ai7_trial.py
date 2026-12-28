import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.backend import ai7_trial
from benchmarks.backend.doudizhu import require
from projects.guandan.game import deal


class AI7Tests(unittest.TestCase):
    def test_unreviewed_source_must_not_run(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mysolve.py"
            path.write_text("raise AssertionError('must not execute')")
            with self.assertRaisesRegex(ValueError, "wrong AI7"):
                ai7_trial.load(path)

    def test_only_the_final_order_is_replaced(self):
        class Agent:
            @staticmethod
            def solve(obs):
                act_score = [max([1, 2, 3])] * len(obs.moves)
                return act_score.index(max(act_score))

            def __call__(self, obs):
                return self.solve(obs)

        class Spy:
            calls = 0

            def pick(self, values):
                require(len(values) == len(game.observe().moves), "unexpected inner reduction")
                self.calls += 1
                return 0

        game = deal(ai7_trial.FIRST, 2)
        candidate = Spy()
        result, _ = ai7_trial.step(game, Agent(), False, candidate)
        self.assertEqual(candidate.calls, 1)
        self.assertEqual(result[1:], (0, 0, game.play(0)))
        self.assertNotIn("max", Agent.solve.__globals__)
