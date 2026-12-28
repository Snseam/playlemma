"""Keep the archived trial, resource gaps and actual dispatch distinct."""

import sys
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from adapters import doudizhu, guandan, pp45
from arena import pp45_match
from benchmarks.backend import rebuild_audit as audit
from benchmarks.backend.rebuild_ledger import ledger


class RebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ledger()
        cls.pins = audit.read(audit.REBUILD / "build.json")["libraries"]

    def test_reproduces_ledger_without_weights_or_native_images(self):
        self.assertEqual(self.data, audit.read(audit.HERE / "rebuild-ledger.json"))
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

    def test_pp_confirmation_and_pair_must_survive_recomputation(self):
        for fault in ("empty", "wall", "score", "used", "fallback", "sample"):
            record = audit.read(audit.REBUILD / "value-confirm.json")
            pairs = audit.read(audit.REBUILD / "pp-confirm.json")
            candidate = record["trials"][0]["candidate"]
            side = pairs["pairs"][0]["sides"][0]
            if fault == "empty":
                record["trials"].clear()
            elif fault == "wall":
                record["processes"][0]["wall_ns"] = 180 * 10**9 + 1
            elif fault == "score":
                side["net"][0] += 1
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
        for mod in (doudizhu, guandan, pp45):
            self.assertEqual(
                set(mod.info()["profiles"]),
                set(regs[mod.__name__.replace(".", "/") + ".py:profiles"]),
            )
        with (
            patch.object(doudizhu.endplay, "choose", return_value="v4.1"),
            patch.object(doudizhu, "select", side_effect=lambda actor, v: v),
        ):
            state = doudizhu.new_game(55)
            self.assertEqual(doudizhu.choose(state, "standard"), "v4.1")
            self.assertEqual(doudizhu.choose(state, "fast"), "v1")
        with patch.object(guandan.policy, "choose", side_effect=lambda obs, profile: profile):
            for profile in ("fast", "standard"):
                self.assertEqual(guandan.choose(guandan.new_game(55), profile), profile)
        arena = regs["arena/pp45_match.py:PLAYERS"]
        service = regs["adapters/pp45.py:profiles"]
        factories = {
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
            self.assertEqual(set(self.data["service_arena_overlap"]), set(service.values()))
