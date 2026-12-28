"""Real temporary SQLite databases. Only the policy loader, clock and split draw are fakes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import ModuleType
import unittest
from unittest.mock import patch

from evolution import absolute, runtime as rt
from pp45.engine import deal
from pp45.player import View


MODEL = "b" * 64
REPORT = "a" * 64


def result(mid, **overrides):
    e = dict(id=mid, status="complete", version="deep", win=True, net=3, opponent="op/1",
             experimental=False, research=True)
    if overrides.get("status", "complete") != "complete":
        e.update(win=None, net=None)
    return e | overrides


def replay(mid, seed, seat=0):
    s = deal(seed)
    moves = []
    while s.winner is None:
        moves.append(0)
        s = s.play(s.actions()[0])
    return result(mid, seed=seed, seat=seat, moves=moves, win=s.winner == seat, net=s.scores[seat])


class AbsoluteTests(unittest.TestCase):
    def test_wilson_boundary_and_first_consumed_cutoff(self):
        # A two-sided 95% Wilson lower bound crosses 50% at 27 losses in 40.
        rows = [(2*i, int(i >= 26), 0) for i in range(40)]
        self.assertIsNone(absolute.detect(rows))
        rows.extend((2*i, i >= 67, 0) for i in range(40, 81))
        self.assertIsNone(absolute.detect(rows[:79]))
        stream = iter(rows)
        evidence = absolute.detect(stream)
        self.assertEqual(evidence["reason"], "absolute_loss")
        self.assertEqual((evidence["window"], evidence["losses"]), (40, 27))
        self.assertAlmostEqual(evidence["loss_lower95"], .52017, places=4)
        self.assertEqual(evidence["cutoff"], 158)
        self.assertEqual(next(stream)[0], 160)
        self.assertEqual(evidence, json.loads(json.dumps(evidence, allow_nan=False)))

    def test_net_needs_consecutive_disjoint_windows_below_the_line(self):
        # Each block is 20 wins and 20 losses. Exactly -0.5 resets the run.
        rows = [(i, i % 2, 1 if i % 2 else loss)
                for block, loss in enumerate((-3, -2, -3, -4))
                for i in range(block*40, (block+1)*40)]
        self.assertIsNone(absolute.detect(rows[:-1]))
        evidence = absolute.detect(iter(rows))
        self.assertEqual(evidence["reason"], "absolute_net")
        self.assertEqual(evidence["cutoff"], 159)
        self.assertEqual(evidence["previous_mean_net"], -1)
        self.assertEqual(evidence["mean_net"], -1.5)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "nested"
        self.clock = self.enterContext(patch.object(rt, "_now", return_value=50.0))
        self.draw = self.enterContext(patch.object(rt.secrets, "randbelow", return_value=0))
        self.policies = ModuleType("evolution.policies")
        self.policies.player = lambda home, version: lambda view: 0
        self.enterContext(patch.dict(sys.modules, {"evolution.policies": self.policies}))

    def state(self):
        return json.loads(json.dumps(rt.status(self.home), allow_nan=False))

    def stage(self, **kwargs):
        params = dict(candidate=MODEL, expected="deep", report_id=REPORT, passed=True)
        rt.stage(self.home, **(params | kwargs))

    def configure(self, **kwargs):
        limits = dict(max_ms=500, max_error_rate=0, window=1, seconds=0, games=1)
        rt.configure(self.home, **(limits | kwargs))

    def play(self, mid, **kwargs):
        version, choose = rt.match_policy(self.home, mid, True)
        self.assertEqual(choose(View.from_state(deal(1))), 0)
        e = result(mid, version=version, experimental=True, **kwargs)
        rt.observe(self.home, e)
        return e

    def test_sticky_assignment_and_manual_rollback(self):
        self.assertEqual(rt.match_policy(self.home, "inflight", True)[0], "deep")
        self.stage()
        self.assertEqual(self.state()["percent"], 5)
        self.assertEqual(rt.match_policy(self.home, "inflight", True)[0], "deep")
        self.assertEqual(rt.match_policy(self.home, "ordinary", False)[0], "deep")
        self.draw.return_value = 5
        self.assertEqual(rt.match_policy(self.home, "control", True)[0], "deep")
        self.draw.return_value = 4
        self.assertEqual(rt.match_policy(self.home, "test", True)[0], MODEL)
        rt.rollback(self.home)
        self.assertEqual(rt.match_policy(self.home, "test", False)[0], MODEL)
        self.assertEqual(rt.match_policy(self.home, "new", True)[0], "deep")
        with self.assertRaises(ValueError):
            rt.observe(self.home, result("test", experimental=True))
        with self.assertRaises(ValueError):
            rt.observe(self.home, result("test", version=MODEL))
        self.assertEqual(self.state()["events"], 0)
        self.assertEqual(list(self.home.iterdir()), [self.home / "runtime.sqlite3"])

    def test_approval_and_artifact_checks(self):
        for args in (dict(passed=1), dict(passed=False), dict(expected="specialist"),
                     dict(candidate="deep"), dict(candidate=MODEL.upper()), dict(report_id="bad"),
                     dict(report_id=REPORT.upper())):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.stage(**args)
        self.policies.player = lambda home, version: lambda view: len(view.actions)
        with self.assertRaises(ValueError):
            self.stage()
        self.assertIsNone(self.state()["canary"])

        def broken(home, version):
            if version == MODEL:
                raise ValueError("artifact changed")
            return lambda view: 0

        self.policies.player = broken
        with self.assertRaises(ValueError):
            self.stage()
        self.policies.player = lambda home, version: lambda view: 0
        self.stage()
        with self.assertRaises(ValueError):
            self.stage(candidate="specialist", report_id="c" * 64)
        self.policies.player = broken
        self.assertEqual(rt.match_policy(self.home, "first", True)[0], "deep")
        self.assertEqual(self.state()["reason"], "load_failed")
        self.policies.player = lambda home, version: lambda view: 0
        with self.assertRaises(ValueError):
            self.stage()

    def test_two_approvals_race_during_shadow(self):
        ready = Barrier(2)

        def player(home, version):
            def choose(view):
                self.assertIsInstance(view, View)
                self.assertEqual(view.opp_n, 3)
                ready.wait(5)
                return 0
            return choose

        def submit(candidate):
            try:
                self.stage(candidate=candidate, report_id=candidate)
            except ValueError:
                return None
            return candidate

        self.policies.player = player
        with ThreadPoolExecutor(2) as pool:
            winners = list(filter(None, pool.map(submit, [MODEL, "c" * 64])))
        self.assertEqual(winners, [self.state()["canary"]])

    def test_measurement_and_both_gates_each_phase(self):
        self.configure(games=2, seconds=60)
        self.stage()
        self.configure()  # Changes may affect a later release, never this report.
        rt.match_policy(self.home, "late", True)
        rt.observe(self.home, result("import", version=MODEL, experimental=True, latency_ms=1))
        rt.match_policy(self.home, "unmeasured", True)
        rt.observe(self.home, result("unmeasured", version=MODEL, experimental=True))
        self.play("practice", practice=True)
        self.play("client", status="invalid", opponent="remote-abc")
        self.assertEqual(self.state()["progress"]["measured"], 0)
        first = self.play("one")
        rt.observe(self.home, first)
        self.assertEqual(self.state()["progress"]["measured"], 1)
        self.play("two")
        self.assertEqual(self.state()["percent"], 5)
        self.clock.return_value += 60
        self.play("three")
        self.assertEqual(self.state()["percent"], 25)
        rt.observe(self.home, result("late", version=MODEL, experimental=True, latency_ms=3))
        self.assertEqual(self.state()["progress"]["total"], 0)
        for name, pct, next_pct in (("b", 25, 100), ("c", 100, 0)):
            self.clock.return_value += 60
            self.play(name + "1")
            self.assertEqual(self.state()["percent"], pct)
            self.assertEqual(rt.match_policy(self.home, name + "formal", False)[0], "deep")
            self.play(name + "2")
            self.assertEqual(self.state()["percent"], next_pct)
        self.assertEqual(self.state()["previous"], "deep")
        self.assertIsNone(self.state()["canary"])
        self.assertEqual(rt.match_policy(self.home, "promoted", False)[0], MODEL)
        with self.assertRaises(ValueError):
            self.stage(candidate="specialist", expected="deep", report_id="f" * 64)
        rt.rollback(self.home)
        self.assertEqual(self.state()["champion"], "deep")
        self.assertEqual(rt.match_policy(self.home, "promoted", False)[0], MODEL)

    def test_no_automatic_increase_without_measured_limits(self):
        self.stage()
        self.clock.return_value += 5 * rt.DAY
        for i in range(201):
            self.play(str(i), latency_ms=2)
        self.assertEqual(self.state()["progress"]["measured"], 201)
        self.assertEqual(self.state()["percent"], 5)

    def test_faults_and_fresh_service_windows(self):
        self.configure(window=2, games=20, max_error_rate=.25)
        self.stage()
        self.play("err1", status="platform_error")
        self.play("ok1")
        self.play("ok2")
        self.play("ok3")
        self.play("lag1", latency_ms=600)
        self.play("ok4")
        self.assertEqual(self.state()["canary"], MODEL)
        e = self.play("err2", status="timeout")
        rt.observe(self.home, e)
        self.assertEqual(self.state()["canary"], MODEL)
        self.play("ok5")
        self.assertIsNone(self.state()["canary"])
        self.assertEqual(self.state()["reason"], "service")

    def test_speeds_do_not_mask_each_other_or_pool_evidence(self):
        self.configure(games=2)
        self.stage()
        self.play("slow-1", speed="slow")
        self.play("fast-1", speed="fast")
        self.play("fast-2", speed="fast")
        self.assertEqual(self.state()["percent"], 5)
        self.assertEqual([g["samples"] for g in self.state()["cohorts"]], [2, 1])
        self.play("slow-2", speed="slow")
        self.assertEqual(self.state()["percent"], 25)
        self.play("slow-3", speed="slow", status="platform_error")
        self.play("fast-3", speed="fast")
        self.play("fast-4", speed="fast")
        self.assertEqual(self.state()["percent"], 25)
        self.play("slow-4", speed="slow", status="platform_error")
        self.assertEqual(self.state()["reason"], "service")

    def test_unauthorized_results_excluded_from_strength_summaries(self):
        rt.match_policy(self.home, "private", False)
        rt.observe(self.home, result("private", research=False))
        rt.match_policy(self.home, "opt-in", True)
        rt.observe(self.home, result("opt-in", experimental=True))
        formal, experiment = self.state()["cohorts"]
        self.assertEqual(formal["completed"], 1)
        self.assertIsNone(formal["win_rate"])
        self.assertIsNone(formal["mean_net"])
        self.assertEqual(experiment["win_rate"], 1)

    def test_invalid_action_and_late_security_event(self):
        self.configure()
        self.stage()
        self.play("bad", status="invalid")
        self.assertIsNone(self.state()["canary"])
        self.stage(report_id="e" * 64)
        _, cached = rt.match_policy(self.home, "old", True)
        self.play("one")
        self.assertEqual(self.state()["percent"], 25)
        rt.observe(self.home, result("old", status="leak", version=MODEL, experimental=True))
        self.assertIsNone(self.state()["canary"])
        self.assertEqual(self.state()["blocked"], [MODEL])
        with self.assertRaises(ValueError):
            cached(View.from_state(deal(55)))
        with self.assertRaises(ValueError):
            self.stage(report_id="d" * 64)
        self.assertEqual(rt.match_policy(self.home, "new", True)[0], "deep")

    def test_research_permissions_and_replay_integrity(self):
        hidden = result("private", research=False, training=True, seed=12345678987654321,
                        moves=["hidden-move"], seat=0, agent_note="hidden-note")
        rt.observe(self.home, hidden)
        rt.observe(self.home, hidden)
        rt.observe(self.home, result("practice", practice=True))
        data = (self.home / "runtime.sqlite3").read_bytes()
        for secret in (b"hidden-move", b"hidden-note", b"12345678987654321"):
            self.assertNotIn(secret, data)
        self.assertIsNone(rt.trigger(self.home, volume=1))
        self.assertEqual(rt.examples(self.home), [])
        actual = replay("yes", 2**100 + 17)
        rt.observe(self.home, actual)
        rt.observe(self.home, replay("swap", actual["seed"], seat=1))
        rt.observe(self.home, result("summary-only"))
        rt.observe(self.home, replay("train", 111) | dict(training=True))
        self.assertEqual(self.state()["eligible"], 3)
        samples = rt.examples(self.home)
        self.assertEqual([s["id"] for s in samples], ["train", "yes"])
        self.assertEqual([s["training"] for s in samples], [True, False])
        self.assertEqual(samples[1]["moves"], actual["moves"])
        self.assertEqual(rt.examples(self.home, 1), samples[:1])
        for bad in (dict(win=not actual["win"]), dict(moves=[False]), dict(moves=[]),
                    dict(moves=actual["moves"] + [0]), dict(seat=True), dict(net=61),
                    dict(research=1), dict(rules="different")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rt.observe(self.home, actual | dict(id="bad") | bad)
        with self.assertRaises(ValueError):
            rt.observe(self.home, result("summary-only", net=0))

    def test_withdrawal_before_or_after_delivery(self):
        one = replay("one", 71) | dict(training=True)
        two = replay("two", 72) | dict(training=True)
        rt.observe(self.home, one)
        rt.restrict(self.home, ["one","two"], True)
        rt.observe(self.home, one)
        rt.observe(self.home, two)
        self.assertEqual([x["training"] for x in rt.examples(self.home)], [False, False])
        rt.restrict(self.home, ["one","two"], False)
        rt.restrict(self.home, ["one","two"], True)
        rt.observe(self.home, one)
        self.assertEqual(rt.examples(self.home), [])
        self.assertIsNone(rt.trigger(self.home,volume=1))

    def test_volume_ack_retries_cooldown_and_new_arrivals(self):
        for i in range(2):
            rt.observe(self.home, result(str(i)))
        pending = rt.trigger(self.home, volume=2)
        self.assertEqual(pending["reason"], "volume")
        for i in range(2, 4):
            rt.observe(self.home, result(str(i)))
        self.assertEqual(rt.trigger(self.home), pending)
        with self.assertRaises(ValueError):
            rt.ack(self.home, "unknown")
        self.assertEqual(rt.trigger(self.home), pending)
        rt.ack(self.home, pending["id"])
        self.clock.return_value += rt.DAY - 1
        self.assertIsNone(rt.trigger(self.home, volume=2))
        rt.ack(self.home, pending["id"])
        self.clock.return_value += 1
        new = rt.trigger(self.home, volume=2)
        self.assertNotEqual(new["id"], pending["id"])
        self.assertEqual(new["count"], 2)
        rt.ack(self.home, new["id"])
        self.clock.return_value += rt.DAY
        self.assertIsNone(rt.trigger(self.home, volume=2))

    def test_fixed_reference_and_disjoint_windows(self):
        # Reference 0/2 losses. A clean window between failures breaks the run.
        for i, win in enumerate([True, True, False, False, True, True, False, False]):
            rt.observe(self.home, result(str(i), win=win))
        for i, args in enumerate([dict(opponent="op/2"), dict(speed="slow"),
                                  dict(version="specialist"), dict(research=False)]):
            rt.observe(self.home, result("mixed" + str(i), win=False, **args))
        self.assertIsNone(rt.trigger(self.home, window=2))
        rt.observe(self.home, result("last-1", win=False))
        self.assertIsNone(rt.trigger(self.home, window=2))
        rt.observe(self.home, result("last-2", win=True))
        self.assertIsNone(rt.trigger(self.home, window=2, excess=.5))  # strict inequality
        pending = rt.trigger(self.home, window=2)
        self.assertEqual(pending["reason"], "loss")
        self.assertEqual(pending["opponent"], "op/1")
        rt.ack(self.home, pending["id"])
        self.clock.return_value += rt.DAY
        for i in range(2):
            rt.observe(self.home, result("fresh" + str(i), win=False))
        self.assertIsNone(rt.trigger(self.home, window=2))
        for i in range(2, 4):
            rt.observe(self.home, result("fresh" + str(i), win=False))
        self.assertNotEqual(rt.trigger(self.home, window=2)["id"], pending["id"])

    def test_absolute_loss_pending_and_fresh_windows_after_ack(self):
        for i in range(40):
            event = result(str(i), win=False, net=-1)
            rt.observe(self.home, event)
            rt.observe(self.home, event)
        pending = rt.trigger(self.home)
        self.assertEqual((pending["reason"], pending["cutoff"]), ("absolute_loss", 40))
        for i in range(40, 80):
            rt.observe(self.home, result(str(i), win=False, net=-1))
        self.assertEqual(rt.trigger(self.home), pending)
        rt.ack(self.home, pending["id"])
        self.clock.return_value += rt.DAY - 1
        self.assertIsNone(rt.trigger(self.home))
        rt.ack(self.home, pending["id"])
        self.clock.return_value += 1
        fresh = rt.trigger(self.home)
        self.assertEqual(fresh["cutoff"], 80)
        self.assertNotEqual(fresh["id"], pending["id"])
        rt.ack(self.home, fresh["id"])
        self.clock.return_value += rt.DAY
        self.assertIsNone(rt.trigger(self.home))
        self.assertEqual(self.state()["champion"], "deep")

    def test_absolute_net_and_relative_rematch_share_watermark(self):
        for i in range(80):
            rt.observe(self.home, result(str(i), win=bool(i % 2), net=1 if i % 2 else -3))
        pending = rt.trigger(self.home)
        self.assertEqual((pending["reason"], pending["cutoff"]), ("absolute_net", 80))
        rt.ack(self.home, pending["id"])
        for i in range(80, 120):
            rt.observe(self.home, result(str(i), win=False, net=-2))
        self.assertIsNone(rt.trigger(self.home, window=20))
        self.clock.return_value += rt.DAY
        # Both tests now fire. Preserve the existing relative signal and consume once.
        relative = rt.trigger(self.home, window=20)
        self.assertEqual((relative["reason"], relative["cutoff"]), ("loss", 120))
        rt.ack(self.home, relative["id"])
        self.clock.return_value += rt.DAY
        self.assertIsNone(rt.trigger(self.home))

    def test_absolute_pair_isolation_and_permissions(self):
        for i in range(39):
            rt.observe(self.home, result(str(i), win=False, net=-3))
        for i, args in enumerate((dict(speed="fast"), dict(opponent="op/2"),
                                  dict(version="specialist"), dict(practice=True),
                                  dict(research=False))):
            rt.observe(self.home, result(f"other-{i}", win=False, net=-3, **args))
        rt.observe(self.home, result("fault", status="timeout"))
        incident = rt.trigger(self.home)
        self.assertEqual(incident["reason"], "anomaly")
        rt.ack(self.home, incident["id"])
        rt.restrict(self.home, ["before", "0"], False)
        for mid in ("before", "0", "new"):
            rt.observe(self.home, result(mid, win=False, net=-3))
        self.assertIsNone(rt.trigger(self.home))
        rt.observe(self.home, result("last", win=False, net=-3))
        pending = rt.trigger(self.home)
        self.assertEqual((pending["version"], pending["speed"], pending["opponent"]),
                         ("deep", "standard", "op/1"))
        rt.restrict(self.home, ["last"], True)  # Training only.
        rt.restrict(self.home, ["other-0"], False)
        self.assertEqual(rt.trigger(self.home), pending)
        rt.restrict(self.home, ["last"], False)
        self.assertIsNone(rt.trigger(self.home))
        rt.observe(self.home, result("replacement", win=False, net=-3))
        fresh = rt.trigger(self.home)
        self.assertNotEqual(fresh["id"], pending["id"])
        rt.ack(self.home, pending["id"])  # A frozen plan may finish after withdrawal.
        self.assertEqual(rt.trigger(self.home), fresh)

    def test_withdrawn_block_can_leave_the_same_absolute_cutoff(self):
        for i in range(80):
            rt.observe(self.home, result(str(i), win=i < 40, net=1 if i < 40 else -1))
        pending = rt.trigger(self.home)
        self.assertEqual((pending["first_seq"], pending["scanned"]), (1, 80))
        rt.restrict(self.home, map(str, range(40)), False)
        fresh = rt.trigger(self.home)
        self.assertEqual((fresh["first_seq"], fresh["scanned"]), (41, 40))
        self.assertEqual(fresh["cutoff"], pending["cutoff"])
        self.assertNotEqual(fresh["id"], pending["id"])
        rt.ack(self.home, pending["id"])
        self.assertEqual(rt.trigger(self.home), fresh)

    def test_anomaly_net_and_different_scopes(self):
        rt.observe(self.home, result("unlicensed", status="timeout", research=False))
        self.assertIsNone(rt.trigger(self.home))
        rt.observe(self.home, result("bad", status="timeout"))
        for i, net in enumerate((2, 1, 1)):
            rt.observe(self.home, result(str(i), net=net))
        incident = rt.trigger(self.home, window=1)
        self.assertEqual(incident["reason"], "anomaly")
        rt.ack(self.home, incident["id"])
        rt.observe(self.home, result("again", status="timeout"))
        rematch = rt.trigger(self.home, window=1)
        self.assertEqual(rematch["reason"], "net")
        rt.ack(self.home, rematch["id"])
        self.assertIsNone(rt.trigger(self.home, window=1))
        rt.observe(self.home, result("other", status="timeout", version="specialist"))
        self.assertEqual(rt.trigger(self.home)["version"], "specialist")

    def test_parallel_redelivery_and_polling(self):
        def worker(_):
            rt.observe(self.home, result("same-id"))
            return rt.trigger(self.home, volume=1)["id"]

        with ThreadPoolExecutor(4) as pool:
            keys = set(pool.map(worker, range(8)))
        self.assertEqual(len(keys), 1)
        self.assertEqual(self.state()["events"], 1)
        rt.ack(self.home, keys.pop())
        self.assertIsNone(rt.trigger(self.home, volume=1))

    def test_post_promotion_fast_withdrawal(self):
        self.configure()
        self.stage()
        for i in range(3):
            self.play(str(i))
        self.assertEqual(self.state()["champion"], MODEL)
        self.play("error1", status="platform_error")
        self.assertEqual(self.state()["champion"], MODEL)
        self.play("error2", status="platform_error")
        self.assertEqual(self.state()["champion"], "deep")

    def test_history_across_generations(self):
        self.configure()
        self.stage()
        for i in range(3):
            self.play("first" + str(i))
        self.stage(candidate="d" * 64, expected=MODEL, report_id="f" * 64)
        self.assertEqual(self.state()["previous"], "deep")
        self.assertEqual(self.state()["rollback_target"], MODEL)
        for i in range(3):
            self.play("second" + str(i))
        self.assertEqual(self.state()["champion"], "d" * 64)
        self.assertEqual(self.state()["previous"], MODEL)
        rt.rollback(self.home)
        self.assertEqual(self.state()["champion"], MODEL)
        self.assertEqual(self.state()["previous"], "deep")
        rt.rollback(self.home)
        self.assertEqual(self.state()["champion"], "deep")
        self.assertIsNone(self.state()["previous"])
        self.assertEqual(self.state()["events"], 6)

    def test_invalid_limits(self):
        for overrides in (dict(games=True), dict(max_ms=float("inf")), dict(window=0),
                          dict(seconds=-1), dict(max_error_rate=1)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.configure(**overrides)
        for args in (dict(volume=0), dict(window=True), dict(excess=float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rt.trigger(self.home, **args)


if __name__ == "__main__":
    unittest.main()
