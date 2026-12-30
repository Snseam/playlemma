"""Offline regression checks for the denominator and its evidence boundaries."""

import ast
import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import inventory as census


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = census.inventory()
        cls.rows = {r["id"]: r for r in cls.data["policies"]}

    def test_identity_sources_and_no_inferred_pass(self):
        counts = self.data["denominator"]
        self.assertEqual(counts["total"], len(self.rows))
        self.assertEqual(counts["total"], sum(counts["by_game"].values()))
        self.assertEqual(self.data["registry_gaps"], [])
        self.assertTrue(self.data["manual_review"])
        for key, row in self.rows.items():
            with self.subTest(policy=key):
                path, symbol = row["entrypoint"].split(":")
                tree = ast.parse((census.ROOT / path).read_text(encoding="utf-8"))
                self.assertIn(symbol, {getattr(n, "name", None) for n in tree.body})
                self.assertEqual(row["backend"], "untested")
                self.assertLessEqual(
                    set(row["external"]), self.data["external_declarations"].keys()
                )
                self.assertLessEqual(set(row["assets"]), self.data["assets"].keys())

    def test_registry_aliases_are_scoped(self):
        refs = self.data["registries"]
        arena = refs["arena/pp45_match.py:PLAYERS"]
        self.assertEqual(len(arena), 13)
        self.assertEqual(refs["adapters/pp45.py:profiles"]["standard"], arena["deep"])
        self.assertEqual(refs["adapters/pp45.py:profiles"]["fast"], arena["v11"])
        self.assertEqual(refs["evolution/policies.py:BUILTINS"]["specialist"], arena["specialist"])
        self.assertEqual(refs["adapters/guandan.py:profiles"]["standard"], "guandan/v2/net")
        self.assertEqual(refs["adapters/doudizhu.py:profiles"]["standard"], "doudizhu/v4.1/v2-bid")
        self.assertEqual(
            refs["engines/doudizhu/player.py:PROFILES"]["standard"], "doudizhu/v2/native"
        )

    def test_new_service_routes_cannot_inherit_replay_evidence(self):
        routes = self.data["current_service_profiles"]
        self.assertEqual(routes["pp45"]["p8"], "pp45/p8/default")
        self.assertEqual(routes["pp45"]["p3"], "pp45/p3/default")
        self.assertEqual(routes["guandan"]["omni"], "guandan/v12/omni")
        self.assertEqual(
            routes["doudizhu"], {"standard": "doudizhu/v9/standard", "fast": "doudizhu/v9/fast"}
        )
        primary = {target for game in routes.values() for target in game.values()}
        self.assertEqual(len(primary), 12)
        untested = set(self.data["service_routes_outside_replay"])
        self.assertEqual(len(untested), 5)
        self.assertEqual(primary - self.rows.keys(), untested)
        self.assertNotIn("p8", self.data["registries"]["adapters/pp45.py:profiles"])
        self.assertNotIn("p3", self.data["registries"]["adapters/pp45.py:profiles"])
        self.assertNotIn("omni", self.data["registries"]["adapters/guandan.py:profiles"])

    def test_historical_bindings_and_archive_members(self):
        refs = self.data["registries"]
        self.assertEqual(
            refs["benchmarks/guandan/v8/match.py:run.PLAYERS"]["V8"],
            "guandan/v8/a1-2000-broad-48-critic",
        )
        self.assertEqual(
            refs["benchmarks/doudizhu/train_bid.py:TEST"]["v3"], "doudizhu/v3/learned-bid-v2-play"
        )
        for config, (file, _) in census.DEVELOPMENT.items():
            self.assertIn(census.PP + "v12_data/" + file, self.rows["pp45/v12/" + config]["assets"])
        for file, digest in census.V14_MEMBERS.items():
            asset = self.data["assets"][census.PP + "v14_data/" + file]
            self.assertEqual(asset["pins"]["bundles/pp45-v14.tar.gz"], digest)

    def test_indirect_files_of_frozen_factories_are_declared(self):
        for key, path in (
            ("v12/strict", "v12_data/roller/e11.bin"),
            ("league13/adaptive", "league13_data/safe.npz"),
        ):
            with self.subTest(key=key):
                self.assertIn(census.PP + path, self.rows["pp45/" + key]["assets"])

    def test_configurations_and_dependencies(self):
        for mode in ("pure", "strict", "time", "deep"):
            self.assertIn("pp45/v12/" + mode, self.rows)
        for name in ("dev6", "dev6-packed"):
            self.assertIn(
                "projects/pp45/v14_data/learn/net0.npz", self.rows["pp45/v14/" + name]["assets"]
            )
        for version in ("v1", "v2", "v4"):
            for goal in ("net", "win"):
                self.assertIn(f"guandan/{version}/{goal}", self.rows)
        for goal in ("net", "win"):
            self.assertIn("engines/guandan/v3.json", self.rows["guandan/v4/" + goal]["assets"])
        self.assertIn("guandan/v2/safe", self.rows)
        self.assertIn("guandan/v3/safe", self.rows)
        self.assertEqual(self.rows["guandan/v6/belief"]["external"], ["DanLM"])
        self.assertFalse(self.rows["guandan/v8/a1-2000-broad-48-critic"]["external"])
        self.assertEqual(len(self.rows["guandan/v9/mean-7"]["assets"]), 2)
        versions = {r["version"] for r in self.rows.values() if r["game"] == "doudizhu"}
        self.assertLessEqual(
            {f"v{i}" for i in range(1, 9)} | {f"v8.{i}" for i in range(1, 7)}, versions
        )
        self.assertIn("doudizhu/v8.3/fixed", self.rows)
        self.assertIn("doudizhu/v8.3/bid123", self.rows)
        self.assertNotIn("doudizhu/v8.6/fixed", self.rows)
        self.assertEqual(
            self.rows["doudizhu/v8.6/bid123"]["external"], ["HyperDou-Net v1.0", "FPDou"]
        )
        self.assertFalse(self.rows["doudizhu/RLCard/rule-v1"]["external"])

    def test_assets_are_separate_from_players(self):
        manifest = json.loads((census.ROOT / "manifests/assets.json").read_text())
        files = {a["path"] for a in manifest["entries"] if a["kind"] == "file"}
        self.assertLessEqual(files, self.data["assets"].keys())
        self.assertFalse(self.data["assets"]["benchmarks/guandan/pressure/model.json"]["required"])
        self.assertTrue(all(b["integrity"] == "not_checked" for b in self.data["bundles"]))
        self.assertFalse(files.intersection(self.rows))
        self.assertEqual(sum(self.data["asset_counts"].values()), len(self.data["assets"]))

    def test_hash_failure_missing_and_unpinned_are_distinct(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / "sample"
            pins = {"test": sha256(b"frozen").hexdigest()}

            def status():
                return census.inspect_asset(root, path.name, pins)["integrity"]

            self.assertEqual(status(), "missing")
            path.write_bytes(b"frozen")
            self.assertEqual(status(), "verified")
            path.write_bytes(b"changed")
            self.assertEqual(status(), "mismatch")
            pins.clear()
            self.assertEqual(status(), "unpinned")
            with self.assertRaises(ValueError):
                census.inspect_asset(root, "../outside", pins)

    def test_new_and_dynamic_names_are_gaps_without_executing_source(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "registry.py"
            source.write_text(
                "raise RuntimeError()\nPLAYERS = {'new': constructor()}\nDYNAMIC = load()"
            )
            fields = {"guandan": [(source.name, "PLAYERS"), (source.name, "DYNAMIC")]}
            with patch.object(census, "REGISTRIES", fields):
                registry, gaps = census.link_registries(root, [])
            self.assertIsNone(registry["registry.py:PLAYERS"]["new"])
            self.assertEqual([gap["reason"] for gap in gaps], ["unmapped", "unreadable_or_dynamic"])

    def test_cli_without_site_packages_or_absolute_paths(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "-S", "-m", "benchmarks.backend.inventory"], cwd=census.ROOT
        )
        self.assertNotIn(str(census.ROOT).encode(), output)
        self.assertEqual(json.loads(output), self.data)


if __name__ == "__main__":
    unittest.main()
