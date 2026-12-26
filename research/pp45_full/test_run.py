"""Invariant checks for paired starts, interventions and exact replay."""
from collections import Counter
import json
import unittest

from research.pp45_full import run


class ExperimentTests(unittest.TestCase):
    def test_fixed_hand_and_stock(self):
        states = [run.initial(run.PLAN["hand_seed"], d) for d in range(2)]
        self.assertEqual(states[0].hands[0], states[1].hands[0])
        self.assertNotEqual(states[0].hands[1], states[1].hands[1])
        for s in states:
            self.assertTrue(Counter(sum(s.hands, ())) <= Counter(run.DECK))

    def test_corrupt_transfer_does_not_pass_replay(self):
        with (run.HERE / "data/games.jsonl").open() as f:
            row = next(r for r in map(json.loads, f) if "transfer" in r)
        key = (row["model"], row["seed"], None)
        self.assertEqual(run.run_one(key, row), row)
        row["transfer"]["net0"] += 1
        with self.assertRaises(ValueError):
            run.run_one(key, row)

    def test_interval_bounds(self):
        for value in [0, 1]:
            low, high = run.estimate([value]*128, binary=True)["ci95"]
            self.assertTrue(0 <= low < high <= 1)

    def test_per_deal_pairing(self):
        report = json.loads((run.HERE / "data/summary.json").read_bytes())
        for name, result in report["starter"].items():
            self.assertEqual(result["first_win"]["n"], run.PLAN[name+"_deals"])
            self.assertAlmostEqual(result["seat0_net_delta"]["mean"], 2*result["first_net"]["mean"], places=5)
        groups = report["lead"]
        self.assertEqual(sum(v["net_gain"]["n"] for k, v in groups.items() if k != "all"),
                         groups["all"]["net_gain"]["n"])


if __name__ == "__main__":
    unittest.main()
