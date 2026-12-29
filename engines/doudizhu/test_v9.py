"""Integration tests for native inference, packaging and the fallback path."""
from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch

from adapters import doudizhu as adapter
from deploy import artifacts
from engines.doudizhu import endplay, player, v9


class ChampionTest(unittest.TestCase):
    def test_release(self):
        info = json.loads((artifacts.ROOT / "benchmarks/doudizhu/v9_acceptance.json").read_bytes())
        self.assertEqual(artifacts.sha(v9.WEIGHTS), info["weights_sha256"])
        self.assertEqual(json.loads(v9.CONFIG.read_bytes()), info["config"])
        for leaf in (*v9.SOURCES, "v9.py", v9.CONFIG.name, v9.WEIGHTS.name):
            self.assertEqual(artifacts.group("engines/doudizhu/" + leaf), "doudizhu")

    def test_native(self):
        self.assertTrue(v9.available())
        self.assertEqual(adapter.info()["engine_version"], "DDZ54-V9.0")
        for profile in ("fast", "standard"):
            s = adapter.new_game(12345)
            while s.turn is not None:
                i = adapter.choose(s, profile)
                self.assertEqual(i, adapter.choose(s, profile))
                if profile == "standard":
                    self.assertEqual(i, adapter.analyze(s, "win")["choice"])
                s = s.step(i)
            self.assertIsNotNone(s.landlord)
            self.assertEqual(sum(adapter.result(s)["scores"]), 0)

    def test_independent_worlds(self):
        # Synthetic continuation at 22 cards. Exercise search even when
        # concurrent callers have different thread-local cache histories.
        s = adapter.new_game(2)
        for i in (0, 2, 1, 21, 1, 6, 1, 1, 0, 0, 0, 7, 1, 2, 0, 0,
                  14, 0, 0, 7, 0, 0, 0, 0, 4, 0, 0, 29, 0, 1, 0, 0):
            s = s.step(i)
        view = s.actor()
        reference = v9._eval_view(view, True)
        self.assertEqual(reference[-1][3], 32)
        with ThreadPoolExecutor(2) as pool:
            for result in pool.map(lambda _: v9._eval_view(view, True), range(4)):
                self.assertEqual(reference, result)

    @patch.object(v9, "CONFIG", v9.HERE / "missing-config.json")
    def test_missing_config(self):
        self.assertFalse(v9.available())

    @patch.object(v9, "WEIGHTS", v9.HERE / "missing-weights.bin")
    def test_legacy(self):
        s = adapter.new_game(12345)
        self.assertEqual(adapter.info()["engine_version"], "DDZ54-V4.1")
        self.assertEqual(adapter.choose(s, "standard"), endplay.choose(s.actor()))
        self.assertEqual(adapter.choose(s, "fast"), player.choose(s.actor(), "v1"))
