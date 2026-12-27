"""The real archive inventory and small, isolated PP45 history databases."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evolution import history
from pp45.engine import deal


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "field"
        self.path = self.home / "history.sqlite3"

    def build(self, *seeds):
        sample = (sorted(seeds), {"sample": len(seeds)}, ["sample"])
        with patch.object(history, "_inventory", return_value=sample):
            return history.prepare(self.home)

    def test_missing_is_not_an_empty_index(self):
        with self.assertRaisesRegex(FileNotFoundError, "prepare"):
            history.overlaps(self.home, [17])
        self.assertFalse(self.home.exists())

    def test_matching_inputs_include_repeats_and_swapped_seats(self):
        # A real cross-protocol collision, using only one seed as the history.
        first, swapped = 731000416, 743001761
        self.assertEqual(deal(first).hands, deal(swapped).hands[::-1])
        self.assertNotEqual(deal(first).turn, deal(swapped).turn)
        self.build(first)
        before = self.path.stat().st_mtime_ns
        with patch.object(history, "_inventory", side_effect=AssertionError):
            inputs = [1, swapped, first, 2**100, -first, swapped, 1]
            self.assertEqual(history.overlaps(self.home, inputs), [swapped, first, -first, swapped])
            self.assertEqual(history.overlaps(self.home, []), [])
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_seed_match_alone_and_full_pair_only(self):
        first, other = 655010174, 655010436
        self.assertEqual(deal(first).hands[0], deal(other).hands[1])
        self.build(first)
        self.assertEqual(history.overlaps(self.home, [other]), [])
        with patch.object(history.engine, "deal", return_value=deal(2)):
            self.assertEqual(history.overlaps(self.home, [first, 2]), [first])

    def test_reuse_and_refresh(self):
        saved = self.build(731000416, 743001761)
        self.assertEqual((saved["seeds"], saved["hands"]), (2, 1))
        self.assertTrue(saved["omissions"])
        with patch.object(history.engine, "deal", side_effect=AssertionError):
            self.assertEqual(self.build(731000416, 743001761), saved)
        # An equal-size change to the source inventory must invalidate the cache.
        self.build(1, 2)
        self.assertEqual(history.overlaps(self.home, [1, 2, 731000416]), [1, 2])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE deals SET hands=zeroblob(30) WHERE seed = 1")
        self.build(1, 2)
        self.assertEqual(history.overlaps(self.home, [-1]), [-1])

    def test_failed_refresh_preserves_last_good_index(self):
        self.build(7)
        with patch.object(history.engine, "deal", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.build(42)
        self.assertEqual(list(self.home.iterdir()), [self.path])
        self.assertEqual(history.overlaps(self.home, [7, 42]), [7])

    def test_archive_includes_formal_training_and_reserved_deals(self):
        seeds, groups, sources = history._inventory()
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(groups["v12_formal"], 71680)
        self.assertEqual(groups["v13_formal"], 4096)
        self.assertEqual(groups["v14_fleet"], 27136)
        self.assertEqual(groups["round13"], 896)
        self.assertIn("projects/pp45/v14_data/fleet/manifest.json", sources)
        self.assertIn("benchmarks/pp45_league/round13/fresh.json", sources)
        self.assertTrue({701000001, 716174096, 721000001, 732003072, 744002048, 757052107,
                         808000600, 821000001, 832001024, 961000001, 974001300, 975607693,
                         982002048, 992721200, 995120800, 996130128, 996140768}.issubset(seeds))
        self.assertTrue({744002049, 832001025, 975607694, 996140769}.isdisjoint(seeds))


if __name__ == "__main__":
    unittest.main()
