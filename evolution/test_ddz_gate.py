"""Local referee replays and synthetic score matrices for DDZ54-call-v1."""
from copy import deepcopy
import json
from math import log
import unittest
from unittest.mock import patch

from evolution import ddz_gate as gate, ddz_policy as policy, store
from projects.doudizhu.rules import VERSION, View, deal, settle


def _direct(seed, seat, model, opponent):
    state = deal(seed)
    while state.turn is not None:
        view = state.actor()
        state = state.step(policy.choose(view, model if view.seat == seat else opponent))
    return settle(state)["scores"][seat], state.landlord


class EvaluationTest(unittest.TestCase):
    def test_six_games_referee_view_and_worker_replay(self):
        candidate, incumbent, proxy = policy.anchor(), policy.baseline(), policy.baseline()
        proxy["weights"][0] = -.1
        seeds = [0xDDD123DEAD0001, 0xDDD123DEAD0002]
        choose = policy.choose

        def public_only(view, model):
            self.assertIsInstance(view, View)
            self.assertFalse(hasattr(view, "hands") or hasattr(view, "seed"))
            if view.landlord is None:
                self.assertEqual(view.bottom, ())
            return choose(view, model)

        with patch.object(policy, "choose", public_only):
            result = gate.evaluate(candidate, incumbent, proxy, seeds)
        replay = gate.evaluate(candidate, incumbent, proxy, seeds, workers=2)
        self.assertEqual((result["deals"], result["games_per_arm"], result["played_games"]), (2, 6, 12))
        self.assertEqual(result["models"], dict(candidate=store.digest(candidate),
                                               incumbent=store.digest(incumbent),
                                               opponent=store.digest(proxy)))
        payload = json.dumps(result, allow_nan=False)
        for word in ("seed", "hand", "actions", "history", "bottom", *map(str, seeds)):
            self.assertNotIn(word, payload)
        for seed, row in zip(seeds, result["rows"], strict=True):
            self.assertEqual(row["id"], store.digest(sorted(deal(seed).hands)))
            for arm, model in (("candidate", candidate), ("incumbent", incumbent)):
                self.assertEqual(list(zip(row[arm], row["landlords"][arm], strict=True)),
                                 [_direct(seed, seat, model, proxy) for seat in range(3)])
        replay["latency_ms"]["candidate"]["mean"] += 1
        self.assertTrue(gate.same_result(json.loads(payload), replay))
        replay["rows"][0]["trace"] = "f" * 64
        self.assertFalse(gate.same_result(result, replay))
        self.assertFalse(gate.same_result(replay, replay))
        self.assertFalse(gate.same_result({}, {}))

    def test_normal_bids_draws_roles_and_self_match(self):
        def choose(view, model):
            if view.landlord is None and model == policy.anchor():
                return len(view.actions) - 1  # Bid three, take the bottom, play singles.
            return 0  # Pass every bid and response, take first legal lead.

        parent, challenger = policy.baseline(), policy.anchor()
        with patch.object(policy, "choose", choose):
            report = gate.evaluate(challenger, parent, parent, [811])
            reverse = gate.evaluate(parent, challenger, challenger, [811])
            tie = gate.evaluate(parent, parent, parent, [811])
        self.assertEqual((report["played_games"], reverse["played_games"], tie["played_games"]), (4, 4, 1))
        self.assertEqual(report["rows"][0]["landlords"]["candidate"], [0, 1, 2])
        self.assertEqual(report["rows"][0]["candidate"], [12, 12, 12])  # Spring.
        self.assertEqual((report["draws"], report["incumbent_draws"]), (0, 3))
        self.assertEqual(report["delta_win"], dict(mean=.5, ci95=[.5, .5]))
        self.assertEqual(report["delta_raw_net"], dict(mean=12, ci95=[12, 12]))
        self.assertEqual(report["roles"]["candidate"]["landlord"]["raw_total"], 36)
        self.assertEqual(reverse["roles"]["candidate"]["farmer"]["games"], 3)
        self.assertEqual(reverse["roles"]["candidate"]["farmer"]["raw_net"], -6)
        self.assertEqual(reverse["incumbent_win"]["mean"], 1 / 3)
        self.assertEqual(reverse["incumbent_raw_net"]["mean"], 0)
        self.assertEqual(tie["win"]["mean"], .5)
        self.assertEqual(tie["draws"], 3)
        self.assertEqual(tie["decisions"], dict(candidate=3, incumbent=3, opponent=12))
        for role in ("farmer", "landlord"):
            self.assertIsNone(tie["roles"]["candidate"][role]["win"])

    def test_clips_each_seat_before_pairing_bootstraps_deals(self):
        rows = [dict(candidate=[-48, 12, 12], incumbent=[-24, 12, 12]),
                dict(candidate=[24, -12, -12], incumbent=[24, -12, -12])]
        stats = gate._summary([gate._values(row) for row in rows])
        self.assertEqual(stats["incumbent_net"], dict(mean=0, ci95=[-4, 4]))
        self.assertEqual(stats["delta_net"], dict(mean=0, ci95=[0, 0]))
        self.assertEqual(stats["delta_raw_net"], dict(mean=-4, ci95=[-8, 0]))
        self.assertEqual(stats["delta_win"], dict(mean=0, ci95=[0, 0]))
        self.assertEqual(stats["win"], dict(mean=.5, ci95=[1 / 3, 2 / 3]))

    def test_equal_development_models_share_only_identical_lineups(self):
        parent, proxy = policy.baseline(), policy.anchor()
        result = gate.evaluate(parent, parent, proxy, [17])
        self.assertEqual(result["played_games"], 3)
        self.assertEqual(result["rows"][0]["candidate"], result["rows"][0]["incumbent"])
        for metric in ("delta_net", "delta_raw_net", "delta_win"):
            self.assertEqual(result[metric], dict(mean=0, ci95=[0, 0]))
        self.assertIn("equals incumbent", str(gate.decide(result, result)["reasons"]))

    def test_bad_inputs_actions_and_model_mutation(self):
        model = policy.baseline()
        for seeds in ([], (1,), [True], [1.5], [[1, 2]], [31, -31]):
            with self.assertRaises(ValueError):
                gate.evaluate(model, model, model, seeds, workers=2)
        for workers in (True, -1, 0, 1.5):
            with self.assertRaisesRegex(ValueError, "workers"):
                gate.evaluate(model, model, model, [21], workers=workers)
        with self.assertRaises(ValueError):
            gate.evaluate(model, model, {}, [1])
        with patch.object(policy, "choose", return_value=False), self.assertRaises(ValueError):
            gate.evaluate(model, model, model, [4])

        def mutate(view, player):
            player["weights"][0] = -1
            return 0

        with patch.object(policy, "choose", mutate), self.assertRaisesRegex(ValueError, "frozen"):
            gate.evaluate(model, model, model, [4])
        self.assertEqual(model, policy.baseline())
        self.assertEqual(gate._latency([x * 10**6 for x in range(100, 0, -1)]),
                         dict(mean=50.5, p95=95, p99=99))


_CANDIDATE, _PARENT, _ANCHOR = ("a" * 64, "b" * 64, "c" * 64)
_SPLIT = (2, -1, -1)


def _batch(tag, score=(12, 12, 12), *, control=_SPLIT, opponent=_PARENT, n=None, extra=0):
    """Synthetic fixtures with exactly one reference settlement for self-play."""
    if n is None:
        n = gate.FINAL_BATCH if opponent == _PARENT else gate.ANCHOR_BATCH
    rows = []
    for i in range(n):
        scores = dict(candidate=list((2, 2, -1) if i < extra else score), incumbent=list(control))
        landlords = {r: [0 if s else None for s in xs] for r, xs in scores.items()}
        rows.append(dict(id=store.digest([tag, i]), trace=store.digest(["trace", tag, i]),
                         landlords=landlords, **scores))
    ids = dict(candidate=_CANDIDATE, incumbent=_PARENT, opponent=opponent)
    games = 4 if opponent in (_CANDIDATE, _PARENT) else 6
    report = dict(rules=VERSION, models=ids, rows=rows, deals=n, games_per_arm=3 * n,
                  played_games=games * n, decisions={r: 100 * n for r in ids},
                  latency_ms={r: gate.LIMITS_MS.copy() for r in ids}, **gate._statistics(rows))
    report["digest"] = gate._receipt(report)
    return report


class PromotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = _batch("A"), _batch("B")
        cls.anchor = _batch("fixed", _SPLIT, opponent=_ANCHOR)

    def test_fixed_protocol_pooled_evidence_and_attempt_budget(self):
        self.assertEqual((gate.FINAL_BATCH, gate.ANCHOR_BATCH, gate.CLIP), (512, 128, 12))
        self.assertEqual(gate.LIMITS_MS, dict(mean=25, p95=100, p99=500))
        a, b = (_batch(tag, _SPLIT, extra=40) for tag in ("a", "b"))
        verdict = gate.decide(a, b, attempt=1)
        self.assertTrue(verdict["passed"], verdict["reasons"])
        self.assertEqual((verdict["alpha"], verdict["critical_e"]), (.025, 40))
        net, win = (verdict["checks"]["pooled.delta_" + m] for m in ("net", "win"))
        self.assertEqual((net["n"], net["floor"], win["floor"], win["target"]), (1024, -16, -2 / 3, -.02))
        self.assertEqual(verdict["pooled"]["delta_raw_net"]["mean"], 80 / 1024)
        self.assertAlmostEqual(net["log_e"], log(sum((1 + f / 16) ** 80
                                                     for f in (.1, .25, .5, .75, .9, .99)) / 6))
        self.assertGreater(net["lower"], 0)
        later = gate.decide(a, b, attempt=2)
        self.assertEqual(later["critical_e"], 120)
        self.assertFalse(later["passed"])
        self.assertFalse(later["checks"]["pooled.delta_net"]["passed"])
        for attempt in (True, 0, -1, 1.5):
            rejected = gate.decide(a, b, attempt=attempt)
            self.assertFalse(rejected["passed"])
            self.assertEqual(rejected["guards"], {})

    def test_null_and_extreme_loss_cannot_pass(self):
        tied = gate.decide(_batch("a", _SPLIT), _batch("b", _SPLIT))
        self.assertFalse(tied["passed"])
        self.assertEqual(tied["checks"]["pooled.delta_net"]["log_e"], 0)
        self.assertTrue(tied["checks"]["pooled.delta_win"]["passed"])
        extreme = gate.decide(*[_batch(k, (-12, -12, -12), control=(-24, 12, 12)) for k in "ab"])
        self.assertFalse(extreme["passed"])
        for item in extreme["checks"].values():
            self.assertAlmostEqual(item["mean"], item["floor"])
            self.assertEqual(item["lower"], item["floor"])
        loss = gate.decide(*[_batch(k, (12, -1, -1), control=(-2, 1, 1)) for k in "ab"])
        self.assertTrue(loss["checks"]["pooled.delta_net"]["passed"])
        self.assertFalse(loss["checks"]["pooled.delta_win"]["passed"])
        self.assertFalse(loss["passed"])

    def test_each_batch_can_veto_even_if_pooled_checks_pass(self):
        for key, score, control in (("delta_raw_net", (-48, 12, 12), _SPLIT),
                                    ("delta_net", (48, -12, -12), _SPLIT),
                                    ("delta_win", (12, -1, -1), (-2, 1, 1))):
            with self.subTest(key=key):
                result = gate.decide(self.a, _batch("B", score, control=control))
                self.assertTrue(all(item["passed"] for item in result["checks"].values()))
                self.assertFalse(result["passed"])
                self.assertFalse(result["guards"]["B"][key]["passed"])
                self.assertIn("B." + key, str(result["reasons"]))

    def test_anchors_are_separate_ordered_vetoes(self):
        other = _batch("self", _SPLIT, opponent=_CANDIDATE)
        reference = gate.decide(self.a, self.b)
        result = gate.decide(self.a, self.b, anchors=[self.anchor, other],
                             expected_anchors=[_ANCHOR, _CANDIDATE])
        self.assertTrue(result["passed"], result["reasons"])
        self.assertEqual(result["checks"], reference["checks"])
        self.assertEqual(result["pooled"], reference["pooled"])
        guard = result["guards"]["anchor[0]"]
        self.assertEqual(guard["delta_win"]["target"], -.05)
        self.assertEqual(guard["delta_net"]["target"], -.10)
        self.assertEqual(guard["delta_raw_net"]["target"], 0)
        short = _batch("short", _SPLIT, opponent=_ANCHOR, n=gate.ANCHOR_BATCH - 1)
        short_result = gate.decide(self.a, self.b, anchors=[short], expected_anchors=[_ANCHOR])
        self.assertIn("exactly 128", str(short_result["reasons"]))
        for reports, expected in (([self.anchor], []), ([], [_ANCHOR]), (None, []),
                                  ([self.anchor, self.anchor], [_ANCHOR, _ANCHOR]),
                                  ([other, self.anchor], [_ANCHOR, _CANDIDATE]),
                                  ([self.anchor], [_PARENT]), ([self.anchor], [None])):
            rejected = gate.decide(self.a, self.b, anchors=reports, expected_anchors=expected)
            self.assertFalse(rejected["passed"])
            self.assertIn("anchor", str(rejected["reasons"]))
        for score, reason in (((-48, 12, 12), "delta_raw_net"), ((48, -12, -12), "delta_net"),
                              ((0, 0, 0), "delta_win")):
            bad = _batch("bad", score, opponent=_ANCHOR, control=(-2, 1, 1))
            rejected = gate.decide(self.a, self.b, anchors=[other, bad],
                                   expected_anchors=[_CANDIDATE, _ANCHOR])
            self.assertFalse(rejected["passed"])
            self.assertFalse(rejected["guards"]["anchor[1]"][reason]["passed"])

    def test_rejects_bad_rows_statistics_identities_and_overlap(self):
        for reason, edit in (
            ("wrong rules", lambda r: r.update(rules="GD108-v1")),
            ("overlapping", lambda r: r["rows"][0].update(id=self.a["rows"][0]["id"])),
            ("duplicate", lambda r: r["rows"][0].update(id=r["rows"][1]["id"])),
            ("complete deals", lambda r: r["rows"].pop()),
            ("rotation", lambda r: r.update(played_games=6 * gate.FINAL_BATCH)),
            ("rotation", lambda r: r["rows"][0]["candidate"].pop()),
            ("integer scores", lambda r: r["rows"][0].update(candidate=[True, 1, 1])),
            ("invalid landlord", lambda r: r["rows"][0]["landlords"].update(candidate=[False, 0, 0])),
            ("multiplier", lambda r: r["rows"][0].update(candidate=[5, 1, 1])),
            ("nonzero draw", lambda r: r["rows"][0]["landlords"].update(candidate=[None, 0, 0])),
            ("self-play", lambda r: r["rows"][0].update(incumbent=[2, -3, 1])),
            ("self-play", lambda r: r["rows"][0]["landlords"].update(incumbent=[0, 2, 0])),
            ("identities differ", lambda r: r["models"].update(candidate="e" * 64)),
            ("equals incumbent", lambda r: r["models"].update(candidate=_PARENT)),
            ("opponent", lambda r: r["models"].update(opponent=_ANCHOR)),
            ("statistics", lambda r: r["delta_raw_net"].update(mean=0)),
            ("statistics", lambda r: r.update(draws=77)),
            ("statistics", lambda r: r["roles"]["candidate"]["farmer"].update(games=8)),
        ):
            with self.subTest(reason=reason):
                edited = deepcopy(self.b)
                edit(edited)
                edited["digest"] = gate._receipt(edited)
                verdict = gate.decide(self.a, edited)
                self.assertFalse(verdict["passed"])
                self.assertIn(reason, str(verdict["reasons"]))
        overlap = _batch("A", _SPLIT, opponent=_ANCHOR)
        bad = gate.decide(self.a, self.b, anchors=[overlap], expected_anchors=[_ANCHOR])
        self.assertIn("overlapping", str(bad["reasons"]))
        self.assertFalse(gate.decide(self.a, {})["passed"])

    def test_timings_validated_separately_from_replay(self):
        edited = deepcopy(self.b)
        edited["rows"][0]["trace"] = "0" * 64
        self.assertIn("digest mismatch", str(gate.decide(self.a, edited)["reasons"]))
        for role in ("candidate", "opponent"):
            for metric, limit in gate.LIMITS_MS.items():
                anchor = deepcopy(self.anchor)
                anchor["latency_ms"][role][metric] = limit + .01
                verdict = gate.decide(self.a, self.b, anchors=[anchor], expected_anchors=[_ANCHOR])
                self.assertFalse(verdict["passed"])
                self.assertIn(f"anchor[0]: {role} {metric} exceeds", str(verdict["reasons"]))
        for bad in (True, float("nan"), -1, gate.LIMITS_MS["mean"] + .01):
            edited = deepcopy(self.a)
            edited["latency_ms"]["candidate"]["mean"] = bad
            self.assertFalse(gate.decide(edited, self.b)["passed"])


if __name__ == "__main__":
    unittest.main()
