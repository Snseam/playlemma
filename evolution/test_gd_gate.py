"""Small referee replays and synthetic, explicitly non-tournament gate fixtures."""
from copy import deepcopy
import json
from math import log
import unittest
from unittest.mock import patch

from projects.guandan.game import Observation, RULES, deal
from evolution import gd_gate as gate, gd_policy


def _direct(seed, level, side, player, opponent):
    state = deal(seed, level)
    while state.turn is not None:
        model = player if state.turn % 2 == side else opponent
        state = state.play(gd_policy.choose(state.observe(), model))
    return state.scores[side]


class PairedTest(unittest.TestCase):
    def test_bootstrap_keeps_both_swaps_and_the_control_together(self):
        rows = [dict(candidate=[3, -1], incumbent=[1, -3]),
                dict(candidate=[1, -3], incumbent=[-3, -3])]
        stats = gate._summary([gate._values(row) for row in rows])
        self.assertEqual(stats["win"], dict(mean=.5, ci95=[.5, .5]))
        self.assertEqual(stats["net"], dict(mean=0, ci95=[-1, 1]))
        self.assertEqual(stats["delta_net"], dict(mean=2, ci95=[2, 2]))
        self.assertEqual(stats["delta_win"], dict(mean=.25, ci95=[0, .5]))

    def test_referee_both_teams_replay_and_privacy(self):
        candidate, parent = gd_policy.baseline(), gd_policy.baseline()
        candidate["weights"][0] = 1.
        deals = [(0x103EED_ECA7FFFF, 2), (0x103EED_ECA7FFEE, 14)]
        choose = gd_policy.choose

        def public_only(obs, model):
            self.assertIsInstance(obs, Observation)
            self.assertFalse(hasattr(obs, "hands") or hasattr(obs, "seed"))
            return choose(obs, model)

        with patch.object(gd_policy, "choose", public_only):
            first = gate.evaluate(candidate, parent, parent, deals)
        second = gate.evaluate(candidate, parent, parent, deals)
        self.assertEqual((first["games_per_arm"], first["played_games"]), (4, 6))
        self.assertEqual(first["incumbent_win"]["ci95"], [.5, .5])
        self.assertEqual(first["incumbent_net"]["ci95"], [0, 0])
        self.assertEqual(first["delta_net"], first["net"])
        self.assertAlmostEqual(first["delta_win"]["mean"], first["win"]["mean"] - .5)
        payload = json.dumps(first, allow_nan=False)
        for key in ("seed", "hand", "actions", "history"):
            self.assertNotIn(key, payload)
        for (seed, level), row in zip(deals, first["rows"], strict=True):
            self.assertNotIn(str(seed), payload)
            for role, model in (("candidate", candidate), ("incumbent", parent)):
                self.assertEqual(row[role], [_direct(seed, level, s, model, parent) for s in (0, 1)])
        second["latency_ms"]["candidate"]["mean"] += 1.
        self.assertTrue(gate.same_result(json.loads(payload), second))
        second["rows"][0]["trace"] = "0" * 64
        self.assertFalse(gate.same_result(first, second))
        self.assertFalse(gate.same_result({}, {}))

    def test_style_proxy_and_no_effect(self):
        parent, proxy = gd_policy.baseline(), gd_policy.baseline()
        proxy["weights"][0] = 1.
        result = gate.evaluate(parent, parent, proxy, [(123, 8)])
        self.assertEqual(result["played_games"], 2)
        self.assertEqual(result["rows"][0]["candidate"],
                         [_direct(123, 8, s, parent, proxy) for s in (0, 1)])
        for key in ("delta_win", "delta_net"):
            self.assertEqual(result[key], dict(mean=0, ci95=[0, 0]))
        self.assertIn("opponent", str(gate.decide(result, result)["reasons"]))

    def test_ordered_worker_replay_across_opponents(self):
        candidate, parent, proxy = (gd_policy.baseline() for _ in range(3))
        candidate["weights"][0] = 1.
        proxy["weights"][1] = 1.
        deals = [(9007, 8), (77, 2), (601, 14)]
        expected_ids = [gate._digest(sorted(deal(*item).hands)) for item in deals]
        for opponent, games in ((parent, 9), (proxy, 12), (candidate, 9)):
            with self.subTest(opponent=opponent):
                direct = gate.evaluate(candidate, parent, opponent, deals)
                replay = gate.evaluate(candidate, parent, opponent, deals, workers=2)
                self.assertTrue(gate.same_result(direct, replay))
                self.assertEqual([row["id"] for row in replay["rows"]], expected_ids)
                self.assertEqual(replay["played_games"], games)
                self.assertEqual(replay["models"]["opponent"], gate._digest(opponent))
                if opponent is candidate:
                    self.assertTrue(all(sum(r["candidate"]) == 0 for r in replay["rows"]))
        # The new pool must use neither the prior self-opponent nor parent-only patches.
        with patch.object(gd_policy, "choose", side_effect=AssertionError("parent policy called")):
            reverse = gate.evaluate(candidate, parent, parent, deals[::-1], workers=2)
        self.assertEqual([r["id"] for r in reverse["rows"]], expected_ids[::-1])
        self.assertEqual(reverse["models"]["opponent"], gate._digest(parent))

    def test_model_mutation_fails_without_leaking_to_the_caller(self):
        model = gd_policy.baseline()

        def mutate(initial, teams, choose):
            teams[0]["weights"][0] = 1.
            return 1, "0" * 64, ([10], [10])

        with patch.object(gate, "_play", mutate), self.assertRaisesRegex(ValueError, "frozen"):
            gate.evaluate(model, model, model, [(3, 8)])
        self.assertEqual(model, gd_policy.baseline())

    def test_input_guards_and_nearest_rank(self):
        parent = gd_policy.baseline()
        for deals in ([], [(1, 15)], [(True, 2)], [(1, 2), (-1, 14)]):
            with self.assertRaises(ValueError):
                gate.evaluate(parent, parent, parent, deals)
        with self.assertRaises(ValueError):
            gate.evaluate({}, parent, parent, [(1, 2)])
        for workers in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "workers"):
                gate.evaluate(parent, parent, parent, [(1, 2)], workers=workers)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gate.evaluate(parent, parent, parent, [(5, 2), (-5, 3)], workers=2)
        self.assertEqual(gate._latency([i * 10**6 for i in range(100, 0, -1)]),
                         dict(mean=50.5, p95=95, p99=99))


_CANDIDATE, _INCUMBENT, _ANCHOR = ("a" * 64, "b" * 64, "c" * 64)


def _batch(label, scores=None, *, opponent=_INCUMBENT, control=(1, -1)):
    """Full-sized synthetic score matrices. No shared hands or real gate receipts."""
    if scores is None:
        scores = [(3, 3)] * 520
    n = len(scores)
    rows = [dict(id=gate._digest([label, i]), trace=gate._digest(["trace", label, i]),
                 level=2 + i % 13, candidate=list(pair), incumbent=list(control))
            for i, pair in enumerate(scores)]
    ids = dict(candidate=_CANDIDATE, incumbent=_INCUMBENT, opponent=opponent)
    games = 3 if opponent in (_CANDIDATE, _INCUMBENT) else 4
    report = dict(rules=RULES, models=ids, rows=rows, deals=n, games_per_arm=2 * n,
                  played_games=games * n, decisions={r: 100 * n for r in ids},
                  latency_ms={r: dict(gate.LIMITS_MS) for r in ids},
                  **gate._summary([gate._values(row) for row in rows]))
    report["digest"] = gate._receipt(report)
    return report


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = _batch("a"), _batch("b")

    def test_pooled_example_vs_legacy_four_tests_and_later_attempt(self):
        # Each old test has factors 1+f, 1-f or 1, for either normalized metric.
        scores = [(3, 3)] * 85 + [(-3, -3)] * 55 + [(3, -3)] * 380
        a, b = _batch("a", scores), _batch("b", scores)
        legacy_e = sum((1 + f)**85 * (1 - f)**55
                       for f in (.1, .25, .5, .75, .9, .99)) / 6
        self.assertAlmostEqual(log(legacy_e), 1.71313089636)
        self.assertLess(legacy_e, 160)
        first = gate.decide(a, b)
        self.assertTrue(first["passed"], first["reasons"])
        self.assertEqual((first["alpha"], first["q"], first["critical_e"]), (.025, .025, 40))
        net, win = (first["checks"]["pooled.delta_" + key] for key in ("net", "win"))
        self.assertEqual((net["n"], win["n"]), (1040, 1040))
        self.assertAlmostEqual(net["mean"], 90 / 520)
        self.assertAlmostEqual(win["mean"], 15 / 520)
        self.assertAlmostEqual(net["log_e"], 4.66910075861)
        self.assertAlmostEqual(win["log_e"], 15.20248708718)
        self.assertGreater(net["lower"], 0)
        self.assertGreater(win["lower"], -.02)
        later = gate.decide(a, b, attempt=2)
        self.assertEqual(later["critical_e"], 120)
        self.assertFalse(later["passed"])
        self.assertIn("pooled.delta_net", str(later["reasons"]))
        self.assertTrue(later["checks"]["pooled.delta_win"]["passed"])
        for attempt in (True, 0, -1, 1.5):
            self.assertFalse(gate.decide(a, b, attempt)["passed"])

    def test_positive_point_gain_needs_evidence_and_win_needs_noninferiority(self):
        a = _batch("a", [(1, -1)] * 520)
        b = _batch("b", [(3, 3)] + [(1, -1)] * 519)
        weak = gate.decide(a, b)
        self.assertFalse(weak["passed"])
        self.assertGreater(weak["checks"]["pooled.delta_net"]["mean"], 0)
        self.assertFalse(weak["checks"]["pooled.delta_net"]["passed"])
        self.assertTrue(weak["checks"]["pooled.delta_win"]["passed"])
        # At the same win point estimate of 50%, uncertain sweeps do not establish NI.
        a = _batch("a", [(3, -1)] * 520)
        b = _batch("b", [(3, 3), (-1, -1)] * 260)
        uncertain = gate.decide(a, b)
        self.assertFalse(uncertain["passed"])
        self.assertTrue(uncertain["checks"]["pooled.delta_net"]["passed"])
        win = uncertain["checks"]["pooled.delta_win"]
        self.assertEqual((win["mean"], win["target"]), (0, -.02))
        self.assertLess(win["lower"], -.02)
        # A small, precise win decrease can still clear the predeclared margin.
        slight = gate.decide(a, _batch("b", [(-1, -1)] * 10 + [(3, -1)] * 510))
        self.assertTrue(slight["passed"], slight["reasons"])
        self.assertLess(slight["checks"]["pooled.delta_win"]["mean"], 0)

    def test_one_batch_cannot_mask_a_reversal(self):
        for key, scores in (("delta_net", [(1, -3)] * 520),
                            ("delta_win", [(-1, -1)] * 21 + [(3, -1)] * 499)):
            result = gate.decide(self.a, _batch("b", scores))
            self.assertTrue(all(c["passed"] for c in result["checks"].values()))
            self.assertFalse(result["passed"])
            self.assertFalse(result["guards"]["B"][key]["passed"])
            self.assertIn("B." + key, str(result["reasons"]))

    def test_rejects_overlap_bad_matrix_and_wrong_models(self):
        for reason, change in (
            ("overlap", lambda b: b["rows"][0].update(id=self.a["rows"][0]["id"])),
            ("duplicate", lambda b: b["rows"][1].update(id=b["rows"][0]["id"])),
            ("every level", lambda b: b["rows"][0].update(level=9)),
            ("complete deals", lambda b: b["rows"].pop()),
            ("team swaps", lambda b: b.update(played_games=2 * 520)),
            ("team swaps", lambda b: b.update(games_per_arm=1040.0)),
            ("signed scores", lambda b: b["rows"][0].update(candidate=[1, True])),
            ("self-play", lambda b: b["rows"][0].update(incumbent=[1, 2])),
            ("identities differ", lambda b: b["models"].update(candidate="c" * 64)),
            ("equals incumbent", lambda b: b["models"].update(candidate="b" * 64)),
            ("opponent", lambda b: b["models"].update(opponent="c" * 64)),
            ("opponent", lambda b: b["models"].update(opponent=_CANDIDATE)),
            ("statistics", lambda b: b["delta_net"].update(mean=0)),
        ):
            with self.subTest(reason=reason):
                b = deepcopy(self.b)
                change(b)
                b["digest"] = gate._receipt(b)
                result = gate.decide(self.a, b)
                self.assertFalse(result["passed"])
                self.assertIn(reason, str(result["reasons"]))
        for n in (104, 507, 533):
            result = gate.decide(self.a, _batch("b", [(3, 3)] * n))
            self.assertFalse(result["passed"])
            self.assertIn("exactly 520", str(result["reasons"]))

    def test_rejects_bad_timings_and_edited_receipts(self):
        self.assertEqual(gate.LIMITS_MS, dict(mean=25, p95=100, p99=500))
        self.assertTrue(gate.decide(self.a, self.b)["passed"])
        for metric, limit in gate.LIMITS_MS.items():
            b = deepcopy(self.b)
            b["latency_ms"]["candidate"][metric] = limit + .01
            self.assertIn(metric, str(gate.decide(self.a, b)["reasons"]))
        b = deepcopy(self.b)
        b["latency_ms"]["candidate"]["mean"] = float("nan")
        self.assertFalse(gate.decide(self.a, b)["passed"])
        b = deepcopy(self.b)
        b["rows"][0]["trace"] = "0" * 64
        self.assertIn("digest mismatch", str(gate.decide(self.a, b)["reasons"]))
        self.assertFalse(gate.decide(self.a, {})["passed"])


class AnchorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = _batch("a"), _batch("b")
        cls.tie = _batch("x", [(1, -1)] * 104, opponent=_ANCHOR)
        cls.self_match = _batch("y", [(2, -2)] * 104, opponent=_CANDIDATE, control=(-2, -1))

    def decide(self, anchors, expected=(_ANCHOR,)):
        return gate.decide(self.a, self.b, anchors=anchors, expected_anchors=expected)

    def test_ties_and_candidate_self_match_are_vetoes_only(self):
        result = self.decide([self.tie, self.self_match], [_ANCHOR, _CANDIDATE])
        self.assertTrue(result["passed"], result["reasons"])
        direct = gate.decide(self.a, self.b)
        self.assertEqual(result["checks"], direct["checks"])
        self.assertEqual(result["critical_e"], direct["critical_e"])
        self.assertEqual(result["guards"]["anchor[0]"]["delta_net"]["mean"], 0)
        self.assertEqual(result["guards"]["anchor[1]"]["delta_net"]["mean"], 1.5)
        self.assertEqual(result["guards"]["anchor[1]"]["opponent"], _CANDIDATE)
        flat = _batch("b", [(1, -1)] * 520)
        weak = gate.decide(_batch("a", [(1, -1)] * 520), flat,
                           anchors=[self.self_match], expected_anchors=[_CANDIDATE])
        self.assertFalse(weak["passed"])
        self.assertIn("pooled.delta_net", str(weak["reasons"]))

    def test_regression_limits_are_per_anchor(self):
        # Ten fewer wins and 20 fewer net levels over 208 games fit both limits.
        small = _batch("x", [(-1, -1)] * 10 + [(1, -1)] * 94, opponent=_ANCHOR)
        result = self.decide([small])
        self.assertTrue(result["passed"], result["reasons"])
        guard = result["guards"]["anchor[0]"]
        self.assertEqual(guard["delta_net"]["target"], -.10)
        self.assertEqual(guard["delta_win"]["target"], -.05)
        for key, scores, control in (("delta_net", (1, -3), (1, -1)),
                                     ("delta_win", (3, -1), (1, 1))):
            bad = _batch("x", [scores] * 104, opponent=_ANCHOR, control=control)
            result = self.decide([bad, self.self_match], [_ANCHOR, _CANDIDATE])
            self.assertFalse(result["passed"])
            self.assertEqual(len(result["reasons"]), 1)
            self.assertIn("anchor[0]." + key, result["reasons"][0])

    def test_expected_digests_are_mandatory_ordered_and_unique(self):
        for reports, expected in (
            ([], [_ANCHOR]), ([self.tie], []), ([self.tie], [None]),
            ([self.tie], ["bad"]), ([self.tie], ["d" * 64]),
            ([self.tie, self.tie], [_ANCHOR, _ANCHOR]),
            ([self.self_match, self.tie], [_ANCHOR, _CANDIDATE]),
            ([_batch("x", [(1, -1)] * 104)], [_INCUMBENT]),
            (None, []), ([], None),
        ):
            with self.subTest(expected=expected):
                result = self.decide(reports, expected)
                self.assertFalse(result["passed"])
                self.assertIn("anchor", str(result["reasons"]))

    def test_anchor_identity_matrix_balance_receipts_and_disjointness(self):
        for reason, change in (
            ("identities differ", lambda x: x["models"].update(candidate="d" * 64)),
            ("identities differ", lambda x: x["models"].update(incumbent="d" * 64)),
            ("overlap", lambda x: x["rows"][0].update(id=self.a["rows"][0]["id"])),
            ("overlap", lambda x: x["rows"][0].update(id=self.b["rows"][0]["id"])),
            ("overlap", lambda x: x["rows"][0].update(id=self.self_match["rows"][0]["id"])),
            ("duplicate", lambda x: x["rows"][0].update(id=x["rows"][1]["id"])),
            ("every level", lambda x: x["rows"][0].update(level=12)),
            ("team swaps", lambda x: x.update(played_games=312)),
            ("statistics", lambda x: x["delta_win"].update(mean=1)),
            ("signed scores", lambda x: x["rows"][0].update(incumbent=[0, 1])),
        ):
            with self.subTest(reason=reason):
                anchor = deepcopy(self.tie)
                change(anchor)
                anchor["digest"] = gate._receipt(anchor)
                result = self.decide([self.self_match, anchor], [_CANDIDATE, _ANCHOR])
                self.assertFalse(result["passed"])
                self.assertIn(reason, str(result["reasons"]))
        for n in (91, 117, 520):
            wrong = _batch("x", [(1, -1)] * n, opponent=_ANCHOR)
            self.assertIn("exactly 104", str(self.decide([wrong])["reasons"]))
        fake = _batch("y", [(3, -1)] * 104, opponent=_CANDIDATE)
        self.assertIn("candidate self-play", str(self.decide([fake], [_CANDIDATE])["reasons"]))
        edited = deepcopy(self.tie)
        edited["rows"][0]["trace"] = "0" * 64
        self.assertIn("digest mismatch", str(self.decide([edited])["reasons"]))

    def test_anchor_timings_checked_independently(self):
        for role in ("candidate", "opponent"):
            for metric, limit in gate.LIMITS_MS.items():
                anchor = deepcopy(self.tie)
                anchor["latency_ms"][role][metric] = limit + .01
                result = self.decide([anchor])
                self.assertFalse(result["passed"])
                self.assertIn(f"anchor[0]: {role} {metric} exceeds", str(result["reasons"]))


if __name__ == "__main__":
    unittest.main()
