"""Keep the archived trial, resource gaps and actual dispatch distinct."""

import signal
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from adapters import doudizhu, guandan, pp45
from arena import pp45_match
from benchmarks.backend import rebuild_audit as audit
from benchmarks.backend import rebuild_run
from benchmarks.backend.inventory import inventory
from benchmarks.backend.rebuild_ledger import check_release, frozen_ledger, ledger


class RebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ledger()
        cls.pins = audit.read(audit.REBUILD / "build.json")["libraries"]

    def test_timeout_stops_the_whole_measurement_group(self):
        cmd = ["/usr/bin/time", "-l", sys.executable, "-"]
        with (
            patch.object(subprocess, "Popen") as start,
            patch.object(rebuild_run.os, "killpg") as kill,
        ):
            child = start.return_value.__enter__.return_value
            child.communicate.side_effect = subprocess.TimeoutExpired(cmd, 1)
            with self.assertRaises(subprocess.TimeoutExpired):
                rebuild_run.run_group(cmd, timeout=1, input=b"pass")
            self.assertIs(start.call_args.kwargs["start_new_session"], True)
            kill.assert_called_once_with(child.pid, signal.SIGKILL)

    def test_reproduces_ledger_without_weights_or_native_images(self):
        # The 950929f ledger is immutable. Compare the live routes and file set
        # here. The explicit rebuild_ledger --check also compares source bytes.
        current, frozen = self.data.copy(), frozen_ledger()
        self.assertEqual(current.pop("source_sha256").keys(), frozen.pop("source_sha256").keys())
        self.assertEqual(current, frozen)
        policies = self.data["policies"]
        self.assertEqual(len(policies), 135)
        trials = [row for row in policies.values() if row["previous_local_trial"]]
        self.assertEqual(
            Counter(r["rebuild"] for r in trials),
            {"blocked": 2, "retain_original": 1, "local_trial": 9},
        )
        for key, row in policies.items():
            with self.subTest(key=key):
                if row["rebuild"] == "blocked":
                    self.assertTrue(row["missing"] and row["unlock"])
                    self.assertFalse(row["rebuild_evidence"])
                if row["historical"]["status"] == "untested":
                    self.assertIn(row["rebuild"], ("order_only", "blocked"))
        self.assertEqual(len(self.data["remaining_untested"]), 11)
        files = self.data["unassigned_manifest_files"]
        self.assertEqual(len(files), 110)
        for path in files:
            row = self.data["resources"][path]
            self.assertTrue(row["disposition"] and row["source"])
            self.assertIs(row["policy_credit"], False)

    def test_release_check_rejects_an_unknown_adapter_even_with_matching_counts(self):
        with patch.dict(self.data["source_sha256"], {"adapters/doudizhu.py": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "ledger drift"):
                check_release(self.data)

    def test_pp_confirmation_and_pair_must_survive_recomputation(self):
        for fault in (
            "empty",
            "wall",
            "short_wall",
            "score",
            "balanced_score",
            "trace",
            "used",
            "fallback",
            "sample",
            "missing_pairs",
        ):
            record = audit.read(audit.REBUILD / "value-confirm.json")
            pairs = audit.read(audit.REBUILD / "pp-confirm.json")
            candidate = record["trials"][0]["candidate"]
            side = pairs["pairs"][0]["sides"][0]
            if fault == "empty":
                record["trials"].clear()
            elif fault == "wall":
                record["processes"][0]["wall_ns"] = 180 * 10**9 + 1
            elif fault == "short_wall":
                record["processes"][0]["wall_ns"] = 1
            elif fault == "score":
                side["net"][0] += 1
            elif fault == "balanced_score":
                for seat, result in enumerate(pairs["pairs"][0]["sides"]):
                    result["net"][0] = (1, -1)[seat] * 1000000
            elif fault == "trace":
                for row in (record["trials"][0]["original"], candidate, *pairs["pairs"][0]["sides"]):
                    row["trajectory_sha256"] = "0" * 64
            elif fault == "missing_pairs":
                pairs = None
            elif fault == "used":
                side["used"] = 0
            elif fault == "fallback":
                candidate["fallbacks"] = 1
            else:
                candidate["timing"]["samples_ns"].pop()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                audit.verify_value(
                    record, audit.pp.CONFIRMATION, self.pins["dense_fixed"], pairs=pairs
                )

    def test_relabelled_regression_cannot_count_as_confirmation(self):
        record = audit.read(audit.REBUILD / "value-fixed.json")
        pairs = audit.read(audit.REBUILD / "pp-pairs.json")
        replacements = dict(zip(audit.pp.SEEDS, audit.pp.CONFIRMATION, strict=True))
        for process in record["processes"]:
            process["seed"] = replacements[process["seed"]]
        for pair, proof in zip(record["trials"], pairs["pairs"], strict=True):
            proof["first"] = replacements[proof["first"]]
            for side in ("original", "candidate"):
                pair[side]["seed"] = proof["first"]
        with self.assertRaises(ValueError):
            audit.verify_value(record, audit.pp.CONFIRMATION, self.pins["dense_fixed"], pairs=pairs)

    def test_skipping_confirmation_preserves_failed_regression(self):
        record = audit.read(audit.REBUILD / "value-fixed.json")
        pair = record["trials"][0]
        pair["candidate"]["peak_rss_bytes"] = audit.LIMIT + 1
        record["trials"][0] = audit.pp.evaluate_pair(pair["original"], pair["candidate"])
        read = audit.read

        def changed(path):
            return record if path.name == "value-fixed.json" else read(path)

        with patch.object(audit, "read", changed):
            decisions = audit.verify(audit.REBUILD, self.pins, confirmation=False)
        self.assertEqual(decisions["pp45/phase2/net1"], "retain_original")
        self.assertEqual(decisions["pp45/phase2/net2"], "confirmation_not_run")

    def test_ai7_rejects_replaced_games_and_impossible_elapsed_time(self):
        for fault in ("trace", "scores", "wall"):
            report = audit.read(audit.REBUILD / "ai7.json")
            if fault == "trace":
                report["trials"][0]["games"][0]["trace_sha256"] = "0" * 64
            elif fault == "scores":
                report["trials"][0]["games"][0]["scores"] = []
            else:
                report["elapsed_ns"] = 1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                audit.verify_ai7(report, self.pins["cpu"])

    def test_reject_missing_ai7_evidence_and_false_fault_hits(self):
        report = audit.read(audit.REBUILD / "ai7.json")
        report["trials"][1]["games"].clear()
        with self.assertRaises(ValueError):
            audit.verify_ai7(report, self.pins["cpu"])
        faults = audit.read(audit.REBUILD / "gd-pairs.json")["faults"]
        faults["missing"]["native_calls"] = 1
        with self.assertRaises(ValueError):
            audit.faults(faults)

    def test_service_and_arena_routes_before_loading_policies(self):
        # Execute the dispatch, stub heavy factories only. No scoring credit.
        regs = self.data["registries"]
        live = inventory()["current_service_profiles"]
        with patch.object(guandan, "which", return_value="clang++"):
            for mod in (doudizhu, guandan, pp45):
                info = mod.info()
                self.assertEqual(set(info["profiles"]), set(live[info["id"]]))
        with patch.object(guandan, "which", return_value=None):
            self.assertEqual(set(guandan.info()["profiles"]), {"standard", "fast"})
        v9 = doudizhu.v9
        state = doudizhu.new_game(55)
        with (
            patch.object(v9, "available", return_value=True),
            patch.object(v9, "_eval_view", return_value=(1, None)) as evaluate,
        ):
            for name in ("standard", "fast"):
                self.assertEqual(doudizhu.choose(state, name), 1)
                evaluate.assert_called_with(state.actor(), use_search=name == "standard", objective="win")
        with (
            patch.object(v9, "available", return_value=False),
            patch.object(v9.endplay, "choose", return_value="v4.1"),
            patch.object(v9.player, "choose", side_effect=lambda actor, v: v),
        ):
            self.assertEqual(doudizhu.choose(state, "standard"), "v4.1")
            self.assertEqual(doudizhu.choose(state, "fast"), "v1")
        omni = SimpleNamespace(choose=lambda obs: "guandan/v12/omni")
        with (
            patch.dict(sys.modules, {"engines.guandan.omni": omni}),
            patch.object(guandan.policy, "choose", side_effect=lambda obs, profile: profile),
        ):
            gd = guandan.new_game(55)
            for profile in ("fast", "standard"):
                self.assertEqual(guandan.choose(gd, profile), profile)
            self.assertEqual(guandan.choose(gd, "omni"), live["guandan"]["omni"])
            for state in (replace(gd, resisted=True), replace(gd, tribute=(object(),))):
                self.assertEqual(guandan.choose(state, "omni"), "standard")
        arena = regs["arena/pp45_match.py:PLAYERS"]
        service = live["pp45"]
        factories = {
            "engines.pp45.p8": SimpleNamespace(choose=lambda v: "pp45/p8/default"),
            "engines.pp45.p3": SimpleNamespace(choose=lambda v: "pp45/p3/default"),
            "v11.player": SimpleNamespace(choose=lambda v: "pp45/v11/selected"),
            "v12.deep": SimpleNamespace(choose=lambda v: "pp45/v12/deep"),
            "v12.player": SimpleNamespace(choose=lambda v, mode: "pp45/v12/" + mode),
            "v13.compact": SimpleNamespace(Specialist=lambda: lambda v: "pp45/v13/specialist"),
            "league13.adaptive": SimpleNamespace(
                Adaptive=lambda: lambda v: "pp45/league13/adaptive",
                League=lambda name: lambda v: "pp45/league13/" + name,
            ),
        }
        with (
            patch.dict(sys.modules, factories),
            patch.object(
                pp45,
                "solve",
                side_effect=lambda view, profile: SimpleNamespace(
                    choice="pp45/objectives/" + profile
                ),
            ),
        ):
            for name in pp45_match.PLAYERS:
                player = pp45_match.player(name)
                target = (
                    "pp45/objectives/" + player.objective
                    if name in pp45_match.GOALS
                    else player(None)
                )
                self.assertEqual(target, arena[name])
            for name in service:
                self.assertEqual(pp45.choose(pp45.new_game(55), name), service[name])
            self.assertEqual(
                set(self.data["service_arena_overlap"]), set(service.values()) & set(arena.values())
            )
