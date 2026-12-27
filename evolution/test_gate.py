"""Short numerical and protocol tests. Synthetic deals are never replay receipts."""

import json
from math import comb
from pathlib import Path
import unittest

import numpy as np

from evolution.gate import _check, judge, summarize


def pair(points):
    """A sweep in either direction, or a split with zero average."""
    games = []
    for seat in (0, 1):
        winner = (seat if points > 0 else 1 - seat) if points else 0
        bombs, left = [0, 0], [0, 0]
        if abs(points) == 60:
            bombs[winner] = 3
            left[1 - winner] = 15
        else:
            left[1 - winner] = abs(points) or 4
        games.append(dict(seat=seat, winner=winner, score=points or (4 if seat == 0 else -4),
                          bombs=bombs, left=left, steps=[int(points != 0), winner]))
    return games


def fixture(n=64, points=12, control="deep", history=()):
    opponents = list(dict.fromkeys(("deep", "specialist", control, *history)))
    rows = [dict(seed=i, batch="A" if i < n else "B",
                 games={control: {o: pair(0) for o in opponents},
                        "new": {o: pair(points) for o in opponents}}) for i in range(2 * n)]
    timing = {v: dict(cpu_ms=1., wall_ms=2., p95_ms=3., p99_ms=4., errors=0, timeouts=0, count=8)
              for v in ("new", *opponents)}
    limits = dict(min_gain=.05, net_margin=.02, win_margin=.01, p95_ms=3., p99_ms=4.)
    return rows, dict(control=control, candidate="new", opponents=opponents, attempt=1,
                      deals_per_batch=n, timing=timing, limits=limits)


class SummaryTest(unittest.TestCase):
    def test_joint_resampling_preserves_opposite_effects(self):
        rows, _ = fixture(8, 60)
        for i, row in enumerate(rows):
            row["games"]["new"][("deep", "specialist")[i % 2]] = pair(-60)
        report = summarize(rows, control="deep", draws=200)
        self.assertEqual(report, summarize(rows, control="deep", draws=200))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["deals"], 16)
        match = report["arms"]["new"]["deep"]
        self.assertEqual((match["double_wins"], match["double_losses"], match["splits"]), (8, 8, 0))
        self.assertLess(match["net"]["ci95"][0], 0)
        self.assertGreater(match["net"]["ci95"][1], 0)
        for name in ("win", "net", "remaining", "shutout", "bombs"):
            delta = report["weighted"]["new"]["delta_" + name]
            self.assertEqual(delta, dict(mean=0, ci95=[0, 0]))

    def test_components_and_win_are_independent_of_net_sign(self):
        rows, _ = fixture(1, 60)
        games = rows[0]["games"]["new"]
        for g in games["specialist"]:
            g["bombs"][g["seat"]] = 0
            g["bombs"][1 - g["seat"]] = 1
            g["left"][1 - g["seat"]] = 3
            g["score"] = -7
        report = summarize(rows[:1], control="deep", draws=16)["arms"]["new"]
        for op, expected in (("deep", [1, 60, 15, 15, 30]), ("specialist", [1, -7, 3, 0, -10])):
            for name, value in zip(("win", "net", "remaining", "shutout", "bombs"), expected):
                self.assertEqual(report[op][name], dict(mean=value, ci95=[value, value]))

    def test_historical_development_regression(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks" / "pp45_league"
        rows = []
        for batch in ("dev-a", "dev-b"):
            for line in (root / batch / "games.jsonl").read_text().splitlines():
                old = json.loads(line)
                games = {arm: {o: pairings[key] for o, pairings in old["games"].items()}
                         for arm, key in (("deep", "control"), ("new", "race"))}
                rows.append(dict(seed=old["seed"], batch="dev", games=games))
        report = summarize(rows, control="deep", draws=100)
        self.assertEqual(report["deals"], 512)
        for match in report["arms"]["new"].values():
            self.assertEqual((match["changed_deals"], match["changed_games"]), (18, 18))
            self.assertEqual((match["changed_net_deals"], match["changed_win_deals"]), (9, 4))
            self.assertEqual(match["delta_net"]["mean"], 2 / 512)
            self.assertEqual(match["delta_win"]["mean"], 1 / 512)
            self.assertEqual(match["delta_net"], report["weighted"]["new"]["delta_net"])
        _, protocol = fixture(256)
        with self.assertRaises(ValueError):
            judge(rows, **protocol)
        # Reproduce the historical statistic in isolation. These are development deals.
        for group, net, win in ((rows[:256], 1.013, 2.044), (rows[256:], .991, .736)):
            pairs = [r["games"]["new"]["deep"] for r in group]
            scores = [sum(g["score"] for g in p) / 2 for p in pairs]
            wins = [sum(g["winner"] == g["seat"] for g in p) / 2 for p in pairs]
            self.assertAlmostEqual(_check(scores, -60, 0, 600)["e"], net, places=3)
            self.assertAlmostEqual(_check(wins, 0, .5, 600)["e"], win, places=3)


class GateTest(unittest.TestCase):
    def test_exact_risk_on_two_fixed_zero_mean_distributions(self):
        # Enumerate the binomial counts, avoiding a noisy simulated error rate.
        n = 35
        for loss in (1, 60):
            p = loss / (60 + loss)
            rejected = [k for k in range(n + 1)
                        if _check([60] * k + [-loss] * (n - k), -60, 0, 600)["passed"]]
            risk = sum(comb(n, k) * p**k * (1 - p)**(n - k) for k in rejected)
            self.assertLessEqual(risk, 1 / 600)
            self.assertIn(n, rejected)

    def test_strict_boundary_sparse_and_extreme_values(self):
        for x, floor in ((0, -60), (.5, 0)):
            flat = _check([x] * 500, floor, x, 1)
            self.assertEqual(flat["e"], 1)
            self.assertFalse(flat["passed"])
        self.assertFalse(_check([0] * 1000 + [60], -60, 0, 600)["passed"])
        self.assertTrue(_check([2] * 320, -60, 0, 600)["passed"])
        self.assertTrue(_check([1, .5] * 35, 0, .5, 600)["passed"])
        self.assertEqual(_check([-120] * 20, -120, 0, 600)["lower"], -120)
        huge = _check([120] * 3000, -120, 0, 600)
        self.assertTrue(huge["passed"])
        self.assertGreater(huge["log_e"], 709)
        self.assertGreater(huge["lower"], 0)
        json.dumps(huge, allow_nan=False)

    def test_strong_candidate_and_changing_control(self):
        for control, history, tests in (("deep", ("old",), 15), ("current", ("old",), 21)):
            rows, protocol = fixture(control=control, history=history)
            result = judge(rows, **protocol)
            self.assertTrue(result["passed"], result["reasons"])
            self.assertEqual(len(result["checks"]), tests)
            self.assertEqual(result["critical_e"], 40 * tests)
            self.assertEqual(result["q"], 1 / (40 * tests))
            self.assertEqual(result["alpha"], .025)
            self.assertEqual(result["checks"]["weighted.delta_net"]["n"], 128)
            self.assertEqual(result["checks"]["direct.A.deep.win"]["n"], 64)
            self.assertTrue(all(c["lower"] > c["target"] for c in result["checks"].values()))
            self.assertNotIn("direct.A.old.win", result["checks"])
            json.dumps(result, allow_nan=False)
            protocol["attempt"] = 2
            later = judge(rows, **protocol)
            self.assertEqual(later["critical_e"], 120 * tests)
            self.assertLess(later["checks"]["weighted.delta_net"]["lower"],
                            result["checks"]["weighted.delta_net"]["lower"])

    def test_zero_effect_and_single_batch_failure(self):
        rows, protocol = fixture(points=0)
        result = judge(rows, **protocol)
        self.assertFalse(result["passed"])
        self.assertIn("weighted.delta_net", result["reasons"])
        self.assertEqual(result["checks"]["direct.A.deep.net"]["e"], 1)
        self.assertEqual(result["checks"]["direct.B.specialist.win"]["e"], 1)
        rows, protocol = fixture()
        for row in rows:
            if row["batch"] == "B":
                row["games"]["new"]["specialist"] = pair(0)
        result = judge(rows, **protocol)
        self.assertIn("direct.B.specialist.win", result["reasons"])
        self.assertIn("direct.B.specialist.net", result["reasons"])
        self.assertTrue(result["checks"]["direct.A.specialist.win"]["passed"])

    def test_later_attempt_requires_stronger_evidence(self):
        rows, protocol = fixture(48)
        first = judge(rows, **protocol)
        later = judge(rows, **(protocol | dict(attempt=2)))
        self.assertTrue(first["passed"])
        self.assertFalse(later["passed"])
        self.assertEqual(first["checks"]["direct.A.deep.net"]["log_e"],
                         later["checks"]["direct.A.deep.net"]["log_e"])
        self.assertEqual((first["critical_e"], later["critical_e"]), (520, 1560))

    def test_pool_cannot_hide_one_opponent_or_a_strict_gain_threshold(self):
        rows, protocol = fixture(128, history=("old",))
        for row in rows:
            row["games"]["new"]["old"] = pair(-1)
        result = judge(rows, **protocol)
        self.assertTrue(result["checks"]["weighted.delta_net"]["passed"])
        self.assertEqual(set(result["reasons"]), {"paired.old.delta_net", "paired.old.delta_win"})
        rows, protocol = fixture()
        protocol["limits"]["min_gain"] = 12
        result = judge(rows, **protocol)
        self.assertEqual(result["reasons"], ["weighted.delta_net"])
        self.assertEqual(result["checks"]["weighted.delta_net"]["e"], 1)

    def test_runtime_and_benchmark_failures(self):
        rows, protocol = fixture()
        protocol["timing"]["new"].update(cpu_ms=2, wall_ms=3, p95_ms=4, p99_ms=5,
                                           errors=1, timeouts=1)
        protocol["timing"]["deep"].update(count=7, errors=1)
        result = judge(rows, **protocol)
        self.assertFalse(result["passed"])
        self.assertTrue(all(c["passed"] for c in result["checks"].values()))
        for name in ("p95_ms", "p99_ms", "deep.cpu_ms", "specialist.wall_ms", "deep.count",
                     "deep.errors", "new.errors", "new.timeouts"):
            self.assertIn("timing." + name, result["reasons"])

    def test_invalid_records_and_protocol_fail_closed(self):
        for mutate in (
            lambda rows, p: rows[0].update(batch="dev"),
            lambda rows, p: rows[0].update(seed=rows[-1]["seed"]),
            lambda rows, p: rows[0]["games"]["deep"].pop("specialist"),
            lambda rows, p: rows[0]["games"]["new"]["deep"].pop(),
            lambda rows, p: rows[0]["games"]["new"]["deep"][1].update(seat=0),
            lambda rows, p: rows[0]["games"]["new"]["deep"][0].update(score=61),
            lambda rows, p: rows[0]["games"]["new"]["deep"][0].update(steps=[True]),
            lambda rows, p: p.update(attempt=0),
            lambda rows, p: p.update(deals_per_batch=True),
            lambda rows, p: p.update(opponents=["deep", "deep"]),
            lambda rows, p: p["timing"].pop("deep"),
            lambda rows, p: p["timing"]["new"].update(cpu_ms=np.nan),
            lambda rows, p: p["timing"]["specialist"].update(count=0),
            lambda rows, p: p["limits"].update(net_margin=120),
            lambda rows, p: p["limits"].update(win_margin=1),
            lambda rows, p: p["limits"].update(min_gain=-1),
            lambda rows, p: p["limits"].pop("p99_ms"),
        ):
            rows, protocol = fixture(2)
            mutate(rows, protocol)
            with self.subTest(case=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                judge(rows, **protocol)
        with self.assertRaises(ValueError):
            summarize([], control="deep")
        with self.assertRaises(ValueError):
            summarize(rows, control="deep", draws=0)


if __name__ == "__main__":
    unittest.main()
