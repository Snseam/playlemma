"""Synthetic data and standard-library DDZ54 only. No NumPy, model or native library."""

import sys
import unittest
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import hd_choice as hd
from benchmarks.backend.test_ranking import Control
from benchmarks.backend.uniform import Uniform


class HDTests(unittest.TestCase):
    def test_exact_inventory(self):
        expected = {"FPDou/score", "FPDou/winrate"}
        for name in ("HyperDou", "v7", "v8", "v8.1", "v8.2", "v8.3", "v8.4"):
            expected.add(name + "/fixed")
        for name in ("HyperDou", "v7", "v8.1", "v8.2", "v8.3", "v8.4", "v8.5", "v8.6"):
            expected.add(name + "/bid123")
        self.assertCountEqual(hd.CASES, ["doudizhu/" + name for name in expected])
        self.assertEqual((hd.FIRST, hd.COUNT, hd.BUDGET_NS), (92020001, 2, 180_000_000_000))

    def test_only_stage_regular_pinned_snapshots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            assets, cache = root / "assets", root / "cache"
            paths = [p for group in hd.FILES.values() for p in group]
            groups, _ = hd.audit.declarations()
            pins = {}
            for path in paths:
                file = assets / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(path.encode())
                pins[path] = {"lock": sha256(path.encode()).hexdigest()}
            first, second, third, last = paths
            pins[second]["another"] = "f" * 64
            pins[third] = {}
            (assets / last).unlink()
            (assets / last).symlink_to(assets / first)
            with patch.object(hd.audit, "declarations", return_value=(groups, pins)):
                hashes, issues = hd.stage(assets, cache)
            self.assertEqual(hashes, {first: pins[first]["lock"]})
            self.assertEqual(
                issues, {second: "unverified", third: "unverified", last: "unsafe_or_unreadable"}
            )
            (assets / first).write_bytes(b"changed")
            staged = cache / Path(first).relative_to(hd.audit.DD)
            self.assertEqual(staged.read_bytes(), first.encode())
            self.assertEqual([p for p in cache.rglob("*") if p.is_file()], [staged])

    def test_empty_root_and_reject_import_or_library_from_assets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.assertEqual(
                hd.stage(root, root / "cache"),
                ({}, {p: "missing" for paths in hd.FILES.values() for p in paths}),
            )
            self.assertFalse(list(root.iterdir()))
            with patch.object(sys, "path", [tmp]), self.assertRaisesRegex(ValueError, "import"):
                hd.run(root, None)
            with self.assertRaisesRegex(ValueError, "library"):
                hd.run(root, root)

    def test_token_labels_first_tie_and_exclude_diagnostics(self):
        probe = hd.Probe(Uniform(Control()))
        logits = [-1.0, 10.0, 0.5, 0.5]
        self.assertEqual(probe.token([0, 2, 3], key=logits.__getitem__), 2)
        # The unrestricted 'overridden' check can disagree, but never selects a token.
        self.assertEqual(probe.token([0, 1, 2, 3], key=logits.__getitem__), 1)
        self.assertEqual(probe.token([2], key=logits.copy().__getitem__), 2)
        self.assertEqual((probe.chooser.calls, probe.chooser.cells, probe.chooser.ties), (1, 3, 1))
        self.assertEqual(probe.inference, {"play_tokens": 2})
        self.assertEqual([event[1] for event in probe.events], [(0, 2, 3), (2,)])
        with self.assertRaisesRegex(ValueError, "order"):
            probe.token([3, 2], key=logits.copy().__getitem__)
        with self.assertRaisesRegex(ValueError, "argmax"):
            probe.pick("bid", (0, 1, 2), [-1.0, 0.0, -0.0], 2)
        with self.assertRaisesRegex(ValueError, "bad scores"):
            probe.pick("objective", (0,), [float("nan")], 0)

    def test_fixed_and_real_auction_keep_seats_and_allow_all_pass(self):
        def seat():
            calls = []

            def actor(view):
                if calls:
                    self.assertEqual(view.seat, calls[0])
                calls.append(view.seat)
                if view.landlord is None:
                    self.assertFalse(view.bottom)
                    return 3
                return 0

            return actor

        deadline = hd.perf_counter_ns() + 2_000_000_000
        for fixed in (False, True):
            result = hd.play_game(hd.FIRST, fixed, seat, hd.Probe(), deadline)
            record = hd.verify(hd.FIRST, result, result)
            self.assertEqual(record["bid"], 1 if fixed else 3)
            self.assertEqual(len(record["bids"]), 3 if fixed else 1)
            if fixed:
                self.assertEqual(record["landlord"], hd.FIRST % 3)
            self.assertEqual(record["steps"], len(result[2]))
        draw = hd.play_game(hd.FIRST, False, lambda: lambda view: 0, hd.Probe(), deadline)
        self.assertEqual(draw[1]["scores"], [0, 0, 0])
        self.assertEqual(len(draw[0]), 3)
        with self.assertRaisesRegex(ValueError, "budget"):
            hd.play_game(hd.FIRST, False, seat, hd.Probe(), 0)
        with self.assertRaises(ValueError):
            hd.play_game(hd.FIRST, False, lambda: lambda view: True, hd.Probe(), deadline)

    def test_no_comparison_means_unchanged(self):
        row = next(r for r in hd.ROWS if r["id"] == "doudizhu/HyperDou/bid123")
        with (
            patch.object(hd, "factory", return_value=lambda: lambda view: 0),
            patch.object(hd.Probe, "observe", return_value=nullcontext()),
        ):
            result = hd.compare(
                row, Uniform(Control()), {hd.FILES[hd.HD][0]: "test"}, hd.perf_counter_ns() + 10**9
            )
        self.assertEqual(result["coverage"], "unchanged")
        self.assertEqual(result["native_calls"], 0)
        self.assertEqual([g["seed"] for g in result["games"]], [92020001, 92020002])
        self.assertEqual([len(t) for t in result["timing_ns"].values()], [6, 6])

    def test_reject_drift_in_actions_successors_scores_and_settlement(self):
        state = hd.rules.deal(hd.FIRST)
        probe = hd.Probe()
        probe.pick("bid", (0, 1), [1.0, -0.0], 0)
        left = ([(0, state, probe.events)], {"scores": [0, 0, 0]}, [1])
        other = hd.Probe()
        other.pick("bid", (0, 1), [1.0, 0.0], 0)
        for step in (
            (1, state, probe.events),
            (0, state.step(0), probe.events),
            (0, state, other.events),
        ):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                hd.verify(hd.FIRST, left, ([step], left[1], [2]))
        with self.assertRaisesRegex(ValueError, "settlement"):
            hd.verify(hd.FIRST, left, (left[0], {"scores": [2, -1, -1]}, [2]))


if __name__ == "__main__":
    unittest.main()
