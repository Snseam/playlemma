from copy import deepcopy
import unittest

from compute.timing import call, corpus, decode, encode, measure, metric, quantile, validate
from pp45.engine import deal
from pp45.player import View


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = corpus("calibration", 1)
        cls.warmup = corpus("warmup", 1)

    def test_corpus_is_deterministic_unique_and_referee_replayable(self):
        self.assertEqual(self.data, corpus("calibration", 1))
        self.assertEqual(len(self.data["positions"]), 6)
        validate(self.data)
        for row in self.data["positions"]:
            view = decode(row["view"])
            self.assertEqual(encode(view), row["view"])
            self.assertGreater(len(view.actions), 1)

    def test_invalid_or_duplicate_public_position_is_rejected(self):
        bad = deepcopy(self.data)
        bad["positions"][1] = deepcopy(bad["positions"][0])
        with self.assertRaisesRegex(ValueError, "Repeated deal"):
            validate(bad)
        bad = deepcopy(self.data)
        bad["positions"][0]["view"]["opp_n"] += 1
        with self.assertRaises(ValueError):
            validate(bad)

    def test_warmup_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            measure(self.data, {"first": lambda v: 0}, self.data)

    def test_complete_call_is_checked_and_timed(self):
        view = View.from_state(deal(113099999))
        r = call(lambda v: len(v.actions) - 1, view)
        self.assertEqual(r["action"], len(view.actions) - 1)
        for k in ("thread_cpu_ms", "process_cpu_ms", "wall_ms"):
            self.assertGreaterEqual(r[k], 0)
        for bad in (True, -1, len(view.actions), (0, {})):
            with self.assertRaisesRegex(ValueError, "illegal"):
                call(lambda v, bad=bad: bad, view)

    def test_interleaved_measurement_covers_all_strata(self):
        r = measure(self.data, {"first": lambda v: 0, "last": lambda v: len(v.actions)-1}, self.warmup)
        self.assertEqual(r["measured_positions"], 6)
        self.assertEqual(sum(x["order"][0] == "first" for x in r["rows"]), 3)
        self.assertEqual(len({x["seed"] for x in r["rows"]}), 6)
        for name, result in r["summary"].items():
            self.assertEqual(result["overall"]["wall_ms"]["n"], 6)
            self.assertEqual(len(result["strata"]), 6)
            for row in r["rows"]:
                expected = 0 if name == "first" else row["legal_actions"] - 1
                self.assertEqual(row["results"][name]["action"], expected)

    def test_nearest_rank_percentiles_and_overruns(self):
        xs = list(range(1, 101))
        self.assertEqual([quantile(xs, q) for q in (.5, .95, .99)], [50, 95, 99])
        m = metric(xs, 95)
        self.assertEqual(m["over_limit"], 5)
        self.assertEqual(m["over_limit_rate"], .05)


if __name__ == "__main__":
    unittest.main()
