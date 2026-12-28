"""The models used in development must match the first-party players on every host."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engines.guandan import stage
from projects.guandan.game import deal, next_deal
from research.guandan.v8.native import Actor
from research.guandan.v9.ensemble import Player as V9
from research.guandan.v10.policy import Player as V10
from research.guandan.v11.engine import Player as V11
from . import gd_gate, gd_native as native, gd_policy as policy


class FrozenPlayers(unittest.TestCase):
    def test_exact_inputs_and_refuse_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in (*native.verify(), native.MANIFEST):
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(native.ROOT / name, dest)
            self.assertEqual(native.verify(root), native.verify())
            (root / "benchmarks/guandan/v10/one/network.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "input changed"):
                native.verify(root)
            (root / native.MANIFEST).write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                native.verify(root)

    def test_legal_exact_concurrent_and_continued_deal(self):
        players = {
            native.V8: Actor(native.ROOT / "benchmarks/guandan/v8/a1/actor-2000.bin"),
            native.V9: V9(), native.V10: V10(), native.V11: V11(),
        }
        all_turns = []
        for i, (schema, original) in enumerate(players.items()):
            model = dict(policy.baseline(), schema=schema)
            staged = dict(model, schema=policy.stage_schema(schema))
            state = deal(5795 + i, 4 + i)
            while state.turn is not None:
                obs = state.observe()
                index = original(obs)
                self.assertEqual(policy.choose(obs, model), index)
                self.assertEqual(policy.choose(obs, staged), index)
                self.assertEqual(native.ranked(schema, obs)[0], (index, 0.))
                all_turns.append((obs, model, index))
                state = state.play(index)
            state = next_deal(state, 684 + i)
            self.assertTrue(state.tribute or state.resisted)
            while state.turn is not None:
                obs = state.observe()
                choice = policy.choose(obs, model)
                self.assertEqual(choice, original(replace(obs, tribute=(), resisted=False)))
                self.assertEqual(native.ranked(schema, obs)[0], (choice, 0.))
                state = state.play(choice)
        with ThreadPoolExecutor(6) as pool:
            results = pool.map(lambda row: policy.choose(*row[:2]), all_turns)
            self.assertEqual(list(results), [row[-1] for row in all_turns])
            ranks = pool.map(lambda row: native.ranked(row[1]["schema"], row[0])[0][0], all_turns)
            self.assertEqual(list(ranks), [row[-1] for row in all_turns])

    def test_ranked_native_features_and_legacy_snapshots(self):
        for base in native.BASES:
            parent = dict(policy.baseline(), schema=base)
            schema = policy.training_schema(parent)
            old = dict(parent, schema=policy.phased_schema(base), weights=[1.] * 60)
            self.assertEqual(policy.training_schema(old), old["schema"])
            self.assertNotEqual(schema, old["schema"])
            self.assertEqual(policy.base_schema(schema), base)
            observed, skipped = set(), 0
            with patch.object(policy.policy, "_evaluate", side_effect=AssertionError), \
                    patch.object(policy.rerank, "candidates", side_effect=AssertionError):
                for seed in range(1423, 1429):
                    state = deal(seed, 7)
                    while state.turn is not None:
                        obs = state.observe()
                        decision = policy.choose(obs, parent)
                        menu = policy._menu(obs, schema)
                        if menu:
                            observed.add(stage.name(obs))
                            options, rows = menu
                            ranked = native.ranked(base, obs)
                            self.assertEqual(options[0], decision)
                            self.assertEqual(tuple(zip(options, (x[1] for x in rows))), ranked)
                            self.assertEqual(len(set(options)), len(options))
                            self.assertLessEqual(len(options), 4)
                            self.assertTrue(all(-1 <= x[1] <= 0 and x[0] == 1 for x in rows[1:]))
                            self.assertEqual(list(ranked), sorted(ranked, key=lambda r: -r[1]))
                            if len(obs.moves) > len(options):
                                missing = next(i for i in range(len(obs.moves)) if i not in options)
                                self.assertFalse(policy._menu(obs, schema, missing))
                                skipped += 1
                        state = state.play(decision)
            self.assertEqual(observed, set(stage.NAMES))
            self.assertGreater(skipped, 0)

    def test_native_champion_can_fit_again(self):
        parent = dict(policy.baseline(), schema=native.V10)
        with patch.object(policy.policy, "_evaluate", side_effect=AssertionError):
            models, stats, proxy = policy.fit(parent, [], 12281)
        self.assertTrue(models)
        self.assertEqual(stats["selfplay_games"], 52)
        self.assertEqual(stats["label_worlds"], 3)
        self.assertEqual(stats["proxy_source"], native.V9)
        for name, counts in stats["stages"].items():
            self.assertGreater(counts["selfplay_positions"], 0, name)
            for info in stats["calibration"]:
                self.assertLessEqual(info["changes"][name] * 100,
                                     counts["calibration_positions"] * info["cap_percent"])
        for model in [*models, proxy]:
            self.assertEqual(model["schema"], policy.training_schema(parent))
            self.assertEqual(policy.training_schema(model), model["schema"])
            policy.validate(model)
            state = deal(51831)
            while state.turn is not None:
                state = state.play(policy.choose(state.observe(), model))
        for model in models:
            draws = [(0x574F524C440000 + i, 2 + i) for i in range(13)]
            result = gd_gate.evaluate(model, parent, parent, draws)
            self.assertGreater(result["delta_net"]["mean"], -1.)
