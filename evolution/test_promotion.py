"""Temporary journals only. Synthetic approval exercises routing, never earns strength credit."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import __main__ as cli, cycle, gate, history, policies, runtime, store, verify
from .test_gate import fixture


class PromotionTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home / "rounds/000001"
        self.args = cli.parser().parse_args(["watch", "--once", "--auto-promote"])
        self.key = policies.register(self.home, dict(policies.BASE, guard=.1))
        # Stub only the expensive offline evidence, use real model loading and release transactions.
        rows, opts = fixture(128, points=60)
        verdict = gate.judge(rows, **opts)
        self.assertIs(verdict["passed"], True)
        self.report = dict(verdict=verdict, selected={"key":self.key}, control="deep", start=1)
        self.receipt = store.digest(self.report)
        store.save(self.home / "history.json", {})
        self.enterContext(patch.object(history, "prepare", return_value={}))
        self.check = self.enterContext(patch.object(verify, "check", return_value=dict(
            candidate=self.key, control="deep", report=self.receipt, passed=True)))
        self.enterContext(patch.object(cli, "show"))
        store.save(self.folder / "plan.json", dict(start=1, protocol=cycle.protocol(), auto_stage=False))
        self.seal()

    def seal(self):
        store.save(self.folder / "report.json", self.report)
        store.save(self.folder / "done.json", dict(report=store.digest(self.report)))

    def test_resume_completed_round_and_rollback_is_final(self):
        self.assertEqual(runtime.match_policy(self.home, "old", False)[0], "deep")
        with patch.object(cycle, "run", return_value=[]):
            cli.schedule(self.args, self.home)
            cli.schedule(self.args, self.home)
        self.check.assert_called_once_with(self.home, self.folder, refit=True, rerun=1)
        state = runtime.status(self.home)
        self.assertEqual((state["champion"], state["previous"], state["canary"], state["percent"]),
                         (self.key, "deep", None, 0))
        self.assertEqual((state["report_id"], state["release"]), (self.receipt, 2))
        self.assertEqual(runtime.match_policy(self.home, "old", True)[0], "deep")
        self.assertEqual(runtime.match_policy(self.home, "new", False)[0], self.key)
        self.assertEqual(runtime.match_policy(self.home, "opted", True)[0], self.key)
        runtime.rollback(self.home)
        self.assertIsNone(verify.promote_latest(self.home))
        self.assertEqual(runtime.match_policy(self.home, "new", False)[0], self.key)
        self.assertEqual(runtime.match_policy(self.home, "restored", False)[0], "deep")
        with self.assertRaisesRegex(ValueError, "already used"):
            runtime.stage(self.home, candidate=self.key, expected="deep", report_id=self.receipt, passed=True)

    def test_newly_completed_round_promotes_without_another_tick(self):
        (self.folder / "done.json").unlink()
        def finish(*args, **kwargs):
            self.assertEqual(runtime.status(self.home)["champion"], "deep")
            self.assertFalse(kwargs["auto_stage"])
            self.seal()
            return [self.report]
        with patch.object(cycle, "run", side_effect=finish), patch.object(cli.status, "summary"):
            cli.schedule(self.args, self.home)
        self.assertEqual(runtime.status(self.home)["champion"], self.key)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parser().parse_args(["watch", "--auto-promote", "--auto-stage"])

    def test_failed_unsealed_or_modified_results_never_promote(self):
        for verdict in (False, 1):
            self.report["verdict"]["passed"] = verdict
            self.seal()
            self.assertIsNone(verify.promote_latest(self.home))
        self.report["verdict"]["passed"] = True
        store.save(self.folder / "report.json", self.report)
        with self.assertRaisesRegex(ValueError, "journal"):
            verify.promote_latest(self.home)
        (self.folder / "done.json").unlink()
        self.assertIsNone(verify.promote_latest(self.home))
        self.check.assert_not_called()
        self.seal()
        self.check.return_value["passed"] = False
        with self.assertRaisesRegex(ValueError, "did not pass"):
            verify.promote_latest(self.home)
        self.assertEqual(runtime.status(self.home)["champion"], "deep")

    def test_stop_and_artifact_checks(self):
        stop = self.home / "STOP"
        stop.touch()
        self.assertIsNone(verify.promote_latest(self.home))
        stop.unlink()
        self.check.side_effect = lambda *a, **kw: (stop.touch(), self.check.return_value)[1]
        with self.assertRaises(InterruptedError):
            verify.promote_latest(self.home)
        stop.unlink()
        self.check.side_effect = None
        store.save(self.home / "models" / (self.key + ".json"), {})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify.promote_latest(self.home)
        self.assertEqual(runtime.status(self.home)["release"], 1)

    def test_rollback_during_verification_invalidates_generation(self):
        def changed(*args, **kwargs):
            runtime.stage(self.home, candidate="specialist", expected="deep", passed=True,
                          report_id="c" * 64)
            runtime.rollback(self.home)
            return self.check.return_value
        self.check.side_effect = changed
        with self.assertRaisesRegex(ValueError, "changed during verification"):
            verify.promote_latest(self.home)
        self.assertEqual(runtime.status(self.home)["champion"], "deep")

    def test_automatic_fault_rollback_survives_reconciliation(self):
        verify.promote_latest(self.home)
        for mid in ("fault1", "fault2"):
            runtime.match_policy(self.home, mid, False)
            runtime.observe(self.home, dict(id=mid, version=self.key, status="platform_error",
                                           opponent="remote-bot", research=False, experimental=False))
        self.assertIsNone(verify.promote_latest(self.home))
        self.assertEqual(runtime.status(self.home)["reason"], "service")
        self.assertEqual(runtime.status(self.home)["champion"], "deep")
