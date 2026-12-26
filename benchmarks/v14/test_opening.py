"""Checks on the V14 opening design and its native shutout counter."""
from collections import Counter
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.v14 import opening as pilot


class PilotTests(unittest.TestCase):
    def test_selection_and_audit_separate(self):
        self.assertNotEqual(pilot.PLAN["selection_domain"], pilot.PLAN["audit_domain"])
        _, v = next(pilot.cases())
        audit = pilot.sample(v.hand, "audit_domain", 8)
        self.assertNotEqual(audit, pilot.sample(v.hand, "selection_domain", 8))
        for hand in audit:
            self.assertTrue(Counter(hand+v.hand) <= Counter(pilot.DECK))
        self.assertEqual(pilot.argmax([7, 7, 2]), 0)

    def test_shutouts_and_scores(self):
        # If the opening hand has at most one possible bomb, a non-shutout
        # scores at most 14+10. A shutout always scores at least 30.
        with TemporaryDirectory() as folder:
            pilot.build(Path(folder))
            pilot.initialize(Path(folder))
            total = 0
            for seed, v in list(pilot.cases())[:5]:
                if sum(n == 4 for n in Counter(v.hand).values()) > 1:
                    continue
                hands = pilot.sample(v.hand, "audit_domain", 16)
                ids = range(len(v.actions))
                for roller in pilot.rollers.values():
                    run = roller.evaluate(v, ids, hands)
                    audit = roller.audit(v, ids, hands)
                    for (points, _), row in zip(run, audit, strict=True):
                        self.assertEqual(row[2], sum(p >= 30 for p in points), seed)
                        total += row[2]
            self.assertGreater(total, 0)

    def test_missing_action_is_detected(self):
        rows = [json.loads(b) for b in (pilot.HERE / "data/openings.jsonl").read_bytes().splitlines()]
        rows[0]["audit"]["small5"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete audit"):
            pilot.summarize(rows)


if __name__ == "__main__":
    unittest.main()
