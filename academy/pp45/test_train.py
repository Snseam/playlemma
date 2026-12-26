"""Unit and referee-transition checks for the development training bank."""
import contextlib
from fractions import Fraction
from functools import lru_cache
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("pp45_training", Path(__file__).with_name("train.py"))
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def referee_values(question, objective):
    """Explicit-world referee simulation, including actual bomb bookkeeping."""
    view = training.view_from_question(question)
    possible = training.sample_hands(view.hand, 1, view.history, 0)
    states = tuple(training.reconstruct(question, other) for other in possible)
    baseline = 10*(view.bombs[0]-view.bombs[1])

    def terminal(state):
        return state.scores[0]-baseline, int(state.winner == 0)

    @lru_cache(None)
    def best(worlds):
        actions = worlds[0].actions()
        rows = [evaluate(worlds, action) for action in actions]
        return max(rows, key=lambda row: training.tie_key(*row, len(worlds), objective))

    def evaluate(worlds, action):
        total_net = total_wins = 0
        survivors = []
        for state in worlds:
            assert state.turn == 0
            state = state.play(action)
            if state.winner is None:
                replies = state.actions()
                assert len(replies) == 1
                state = state.play(replies[0])
            if state.winner is None:
                survivors.append(state)
            else:
                net, wins = terminal(state)
                total_net += net
                total_wins += wins
        if survivors:
            net, wins = best(tuple(survivors))
            total_net += net
            total_wins += wins
        return total_net, total_wins

    return [evaluate(states, action) for action in view.actions], len(states)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = training.load_jsonl(training.HERE/"data/questions.jsonl")
        cls.answers = training.load_jsonl(training.HERE/"data/answers.jsonl")

    def test_bank_coverage_and_real_choices(self):
        kinds = {m["kind"] for q in self.questions for m in q["actions"]}
        self.assertEqual(kinds, {"single", "pair", "triple", "bomb", "four", "straight", "pairs", "plane"})
        for answer in self.answers:
            losses = [Fraction(row["regret_fraction"]) for row in answer["objectives"]["net"]["action_values"]]
            self.assertGreaterEqual(max(losses), Fraction(1, 2))
        ids = {q["id"] for q in self.questions}
        for q, answer in training.targeted_cases():
            self.assertIn(q["id"], ids)

    def test_bank_recompute(self):
        with contextlib.redirect_stdout(io.StringIO()):
            training.verify(SimpleNamespace(data=training.HERE/"data"))

    def test_explicit_referee_all_objectives(self):
        for i in range(100):
            question, answer = self.questions[i], self.answers[i]
            for objective in training.OBJECTIVES:
                pairs, count = referee_values(question, objective)
                for (net, wins), row in zip(pairs, answer["objectives"][objective]["action_values"]):
                    self.assertEqual(Fraction(net, count), Fraction(row["expected_net_fraction"]))
                    self.assertEqual(Fraction(wins, count), Fraction(row["win_probability_fraction"]))

    def test_grade_all_primary_ties(self):
        answer = next(a for a in self.answers if len(a["objectives"]["net"]["optimal_action_ids"]) > 1)
        for index in answer["objectives"]["net"]["optimal_action_ids"]:
            row = training.grade_submission({"id": answer["id"], "action_id": index}, {answer["id"]: answer})
            self.assertTrue(row["optimal"])
            self.assertEqual(row["regret_fraction"], "0")
        for bad in (-1, 999, True, "1"):
            with self.assertRaises(ValueError):
                training.grade_submission({"id": answer["id"], "action_id": bad}, {answer["id"]: answer})

    def test_question_has_no_answer_or_seed(self):
        allowed = {"schema_version", "id", "rules", "hand", "opponent_count", "target", "history", "secured_bombs", "actions"}
        for question in self.questions:
            self.assertEqual(set(question), allowed)
            self.assertEqual(training.public_question(training.view_from_question(question)), question)

    def test_target_objectives_and_tie_choice(self):
        for answer in self.answers:
            for objective in training.OBJECTIVES:
                data = answer["objectives"][objective]
                scores = [Fraction(r["fraction"]) for r in data["action_values"]]
                self.assertEqual(data["optimal_action_ids"], [i for i, s in enumerate(scores) if s == max(scores)])
                self.assertIn(data["choice"], data["optimal_action_ids"])
                for row in data["action_values"]:
                    net, win = Fraction(row["expected_net_fraction"]), Fraction(row["win_probability_fraction"])
                    value = net if objective == "net" else win if objective == "win" else net+3*(2*win-1)
                    self.assertEqual(Fraction(row["fraction"]), value)

    def test_candidate_deterministic_and_public(self):
        first = None
        for seed in range(880000001, 880000101):
            first = training.candidate(seed)
            if first:
                break
        self.assertIsNotNone(first)
        self.assertEqual(first, training.candidate(seed))
        self.assertNotIn("seed", first[0])

    def test_blind_practice_records_after_submission(self):
        q, a = self.questions[0], self.answers[0]
        output = io.StringIO()
        answers_loaded = False
        original = training.load_jsonl
        def load(path):
            nonlocal answers_loaded
            if path.name == "answers.jsonl":
                answers_loaded = True
            return original(path)
        def respond(prompt):
            self.assertFalse(answers_loaded)
            return str(a["objectives"]["net"]["choice"]) if "编号" in prompt else "比较两条路线的新增净分"
        with tempfile.TemporaryDirectory() as directory, patch.object(training, "load_jsonl", load), patch("builtins.input", respond), contextlib.redirect_stdout(output):
            record = Path(directory)/"responses.jsonl"
            training.practice(SimpleNamespace(data=training.HERE/"data", shuffle=1, id=q["id"], count=1, objective="net", record=record))
            saved = original(record)
            self.assertEqual(len(saved), 1)
            self.assertTrue(saved[0]["optimal"])
            self.assertEqual(saved[0]["reason"], "比较两条路线的新增净分")
        self.assertIn("完成 1 题", output.getvalue())


if __name__ == "__main__":
    unittest.main()
