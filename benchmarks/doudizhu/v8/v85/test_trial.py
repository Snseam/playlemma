"""Use the registered archive only. These tests never add deals."""
from copy import deepcopy
import gzip
import json
import unittest

from benchmarks.doudizhu.v8.v85 import audit, trial


class V85(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = gzip.decompress((trial.DIR/"games.jsonl.gz").read_bytes())
        cls.records = list(map(json.loads,rows.splitlines()))
        cls.changed = next((r["seed"],s,g,r["reruns"][s])
                           for r in cls.records for s,g in enumerate(r["control"])
                           if trial.trigger(g["overrides"]))

    def test_protocol(self):
        trial.verify()
        self.assertEqual([r["seed"] for r in self.records],list(range(trial.FIRST,trial.FIRST+trial.N)))
        self.assertFalse(trial.REGRESSION[1]>=trial.FIRST)

    def test_wrong_team_and_missing_response(self):
        seed,side,old,new = self.changed
        audit.replay(seed,side,old,False)
        audit.replay(seed,side,new,True)
        with self.assertRaisesRegex(ValueError,"inadmissible"):
            audit.replay(seed,side,old,True)
        bad = deepcopy(old)
        trial.trigger(bad["overrides"])[2] = "partner"
        with self.assertRaisesRegex(ValueError,"inadmissible"):
            audit.replay(seed,side,bad,False)
        with self.assertRaisesRegex(ValueError,"first disagreement"):
            audit.first_difference(seed,side,old,old,None)

    def test_sums_and_all_deletions_from_original_seat_scores(self):
        stats = json.loads((trial.DIR/"results.json").read_bytes())
        def points(g,side):
            ll = g["landlord"]
            return sum(s for i,s in enumerate(g["scores"]) if int(i!=ll)==side)
        differences = []
        for r in self.records:
            total = 0
            for side,old in enumerate(r["control"]):
                new = r["reruns"][side] or old
                total += points(new["game"],side)-points(old["game"],side)
            differences.append(total)
        d = stats["delta"]["net"]
        self.assertEqual(sum(differences),d["total"])
        means = [(sum(differences)-n)/(2*(len(differences)-1)) for n in differences]
        self.assertEqual(round(min(means),7),d["leave_one"]["minimum"]["mean"])
        self.assertEqual(round(max(means),7),d["leave_one"]["maximum"]["mean"])

    def test_hidden_replacement_preserves_responder_view(self):
        seed,side,old,new = self.changed
        from benchmarks.doudizhu.v8.v84.audit import substitute
        from projects.doudizhu.rules import deal
        from benchmarks.doudizhu.v8.v85.policy import context
        g = deal(seed)
        ply = trial.trigger(old["overrides"])[0]
        for i in (old["game"]["bids"]+old["game"]["actions"])[:ply]:
            g = g.step(i)
        alt = substitute(g)
        self.assertNotEqual(alt.hands,g.hands)
        self.assertEqual(alt.actor(),g.actor())
        self.assertEqual(context(alt.actor()),"opponent")


if __name__=="__main__":
    unittest.main()
