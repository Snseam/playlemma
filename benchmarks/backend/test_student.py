"""PP45 Student/Agent routing controls without native libraries or model files."""

import unittest
from hashlib import sha256
from io import BytesIO
from statistics import fmean
from types import SimpleNamespace
from unittest.mock import Mock, patch

from challenge import agent, student

from benchmarks.backend import student as replay
from benchmarks.backend.doudizhu import bits
from benchmarks.backend.test_ranking import Control
from benchmarks.backend.uniform import Uniform


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.view = SimpleNamespace(
            hand=(3, 3, 4, 5, 6, 7, 8, 9, 10),
            opp_n=4,
            seat=0,
            history=(),
            actions=tuple(SimpleNamespace(cards=(x,)) for x in (3, 5)),
        )
        self.hands = ((4,), (7,), (9,))
        self.cpu = Uniform(Control())

    def actor(self, cls):
        def infer(view, hands, top):
            rows = {1: ([1, 1, 2], [1, 1, 1]), 0: ([-2, 2, 0], [-1, 1, -1])}
            if not hands:
                rows = {i: ([], []) for i in rows}
            return [0.0, 0.5], rows, None

        actor = object.__new__(cls)
        actor.infer = Mock(side_effect=infer)
        if cls is agent.Agent:
            actor.logp = Mock(return_value=[0.0, -1.0, -2.0])
        return actor

    def decide(self, actor, cpu=None):
        probe = replay.Probe(actor, cpu)
        with (
            patch.object(student, "sample_hands", return_value=self.hands),
            patch.object(agent, "sample_hands", return_value=self.hands),
            probe.instrument(),
        ):
            self.assertEqual(actor.choose(self.view), 1)
        return probe

    def test_default_student_checks_actual_order_and_all_losing_rows(self):
        actor = self.actor(student.Student)
        original = self.decide(actor)
        candidate = self.decide(actor, self.cpu)
        candidate.verify(original)
        actor.infer.assert_called_with(self.view, self.hands, 7)
        self.assertEqual(candidate.native, (4 / 3, 1.0, 0.0, -1 / 3))
        self.assertEqual([i for i, _ in candidate.scores], [1, 0])
        # A permutation leaves means and the selected action unchanged.
        candidate.rows[2].reverse()
        with self.assertRaisesRegex(ValueError, "inference"):
            candidate.verify(original)

    def test_combined_score_and_tie_break_are_bitwise_observed(self):
        actor = self.actor(student.Student)
        original = self.decide(actor)
        candidate = self.decide(actor, self.cpu)
        self.assertEqual(original.scores[-1], (0, bits((5.0 * (-1 / 3), 0.0))))
        candidate.scores[-1] = (0, bits((5.0 * (-1 / 3), -0.0)))
        with self.assertRaisesRegex(ValueError, "selection score"):
            candidate.verify(original)

    def test_v7_bypasses_both_uniform_opening_and_nonuniform_posterior(self):
        for history in ((), ((1, self.view.actions[0]),)):
            with self.subTest(history=history):
                self.view.history = history
                actor = self.actor(agent.Agent)
                original = self.decide(actor)
                candidate = self.decide(actor, self.cpu)
                candidate.verify(original)
                actor.infer.assert_called_with(self.view, self.hands, 8)
                self.assertEqual(bool(history), actor.logp.called)
                self.assertIsNotNone(candidate.posterior)
                self.assertEqual(candidate.posterior == bits([1 / 3] * 3), not history)
                self.assertFalse(candidate.native or candidate.means or self.cpu.layouts)
                self.assertEqual(len(candidate.scores), 2)
                self.assertEqual(candidate.network_scores, 2)
                self.assertEqual(candidate.raw_cells, 12)
                candidate.posterior = None
                with self.assertRaisesRegex(ValueError, "posterior"):
                    candidate.verify(original)

    def test_v7_only_real_student_fallback_can_hit(self):
        self.view.opp_n = 1
        actor = self.actor(agent.Agent)
        original = self.decide(actor)
        candidate = self.decide(actor, self.cpu)
        candidate.verify(original)
        self.assertIsNone(candidate.posterior)
        self.assertEqual(candidate.native, (4 / 3, 1.0, 0.0, -1 / 3))
        actor.logp.assert_not_called()

    def test_v7_no_compatible_hands_never_reduces(self):
        self.hands = ()
        actor = self.actor(agent.Agent)
        original = self.decide(actor)
        candidate = self.decide(actor, self.cpu)
        candidate.verify(original)
        self.assertEqual(candidate.scores, [(0, bits([0.0])), (1, bits([0.5]))])
        self.assertFalse(candidate.posterior or candidate.native or self.cpu.layouts)

    def test_invalid_posterior_restores_every_binding(self):
        actor = self.actor(agent.Agent)
        infer, weights = actor.infer, actor.weights
        self.view.history = ((1, self.view.actions[0]),)
        actor.logp.return_value = [float("nan")] * 3
        with self.assertRaisesRegex(ValueError, "invalid posterior"):
            self.decide(actor, self.cpu)
        self.assertIs(actor.infer, infer)
        self.assertEqual(actor.weights, weights)
        self.assertIs(student.fmean, fmean)
        self.assertNotIn("max", vars(agent))
        self.assertNotIn("max", vars(student))
        self.assertFalse(self.cpu.layouts)


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.path = replay.PP + "challenge_data/v6-4.bin"
        self.pin = sha256(b"v6").hexdigest()
        self.pins = {"manifests/assets.json": self.pin, replay.ARCHIVE: self.pin}
        self.row = {
            "id": "pp45/v7/default",
            "entrypoint": replay.PP + "challenge/agent.py:Agent",
            "assets": [self.path],
            "external": [],
        }
        self.census = {
            "policies": [self.row],
            "assets": {self.path: {"integrity": "missing", "pins": self.pins}},
        }

    def test_only_named_file_is_read_against_both_checkout_pins(self):
        with patch.object(replay.Path, "open", autospec=True, return_value=BytesIO(b"v6")) as read:
            result = replay.validate_asset(self.census, replay.V7, replay.ROOT)
        self.assertEqual(result, (self.path, self.pin))
        read.assert_called_once_with(replay.ROOT / self.path, "rb")
        with (
            patch.object(replay.Path, "open", return_value=BytesIO(b"other")),
            self.assertRaisesRegex(ValueError, "wrong student file"),
        ):
            replay.validate_asset(self.census, replay.V7, replay.ROOT)

    def test_conflicting_missing_pins_and_wrong_entry_fail_before_asset_read(self):
        with patch.object(replay.Path, "open") as read:
            self.pins[replay.ARCHIVE] = "wrong"
            with self.assertRaisesRegex(ValueError, "configuration"):
                replay.validate_asset(self.census, replay.V7, replay.ROOT)
            del self.pins[replay.ARCHIVE]
            with self.assertRaisesRegex(ValueError, "configuration"):
                replay.validate_asset(self.census, replay.V7, replay.ROOT)
            self.pins[replay.ARCHIVE] = self.pin
            self.row["entrypoint"] = replay.PP + "challenge/student.py:Student"
            with self.assertRaisesRegex(ValueError, "configuration"):
                replay.validate_asset(self.census, replay.V7, replay.ROOT)
        read.assert_not_called()

    def test_wrong_loaded_parameters_are_rejected(self):
        actor = object.__new__(student.Student)
        actor.lib = SimpleNamespace(_name=str(replay.STUDENT))
        actor.params = b"other"
        with (
            patch.object(student.Student, "current", actor, create=True),
            self.assertRaisesRegex(ValueError, "loaded student"),
        ):
            replay.check_model(actor, "v6/default", self.pin)
