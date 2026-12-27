"""No additional games. Check the frozen schedule, semantics and archived traces."""
from collections import Counter
from copy import deepcopy
import gzip
import json
import unittest

from benchmarks.doudizhu.v8.v86 import audit, policy, trial
from projects.doudizhu.rules import PASS, ROCKET, View, legal, parse, plays


class Review(unittest.TestCase):
    def test_activation(self):
        for hand in ("4444","XY","TTTTXY","33345XYA","3345X","222","9Y"):
            h = parse(hand)
            self.assertEqual(policy.holds(h),bool(plays(h,"bomb")))
        h = parse("3456666XY")
        target = plays(parse("3"))[0]
        for leader,expected in ((0,True),(2,False),(None,False)):
            m = target if leader is not None else None
            v = View(1,h,(11,len(h),9),0,(),2,(),m,leader,legal(h,m))
            self.assertEqual(policy.window(v),expected)
            self.assertEqual(audit.matches(v),expected)

    def test_nontrump_consumption(self):
        h = parse("444456XY")
        for m in (*plays(h),PASS):
            split = (m.kind not in ("bomb","rocket") and
                     any(r in parse("4XY") for r in m.cards))
            self.assertEqual(audit.breaks(h,m),split)
        self.assertFalse(audit.breaks(h,ROCKET))

    def test_schedule_and_intervention(self):
        trial.verify()
        self.assertGreaterEqual(trial.FIRST,trial.prior.FIRST+trial.prior.N)
        r = dict(eligible=[7,12],overrides=[[5,2,"opponent",1],[12,1,"opponent",2]])
        self.assertEqual(trial.trigger(r)[0],12)
        self.assertEqual(audit.filtered(r)["overrides"],r["overrides"][1:])


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(map(json.loads,gzip.decompress((trial.DIR/"games.jsonl.gz").read_bytes()).splitlines()))

    def test_wrong_window_rejected(self):
        r,s,g = next((r,s,g) for r in self.rows for s,g in enumerate(r["control"]) if trial.trigger(g))
        with self.assertRaisesRegex(ValueError,"excluded window"):
            audit.scope(r["seed"],s,g,True,Counter())
        bad = deepcopy(g)
        bad["eligible"] = []
        with self.assertRaisesRegex(ValueError,"incorrect review window"):
            audit.scope(r["seed"],s,bad,False,Counter())

    def test_score_and_whole_deal_leave_one(self):
        report = json.loads((trial.DIR/"results.json").read_bytes())
        diffs = []
        self.assertEqual(len(self.rows),trial.N)
        for r in self.rows:
            d = 0
            for side,old in enumerate(r["control"]):
                def team(record):
                    g = record["game"]
                    return sum(x for i,x in enumerate(g["scores"]) if int(i!=g["landlord"])==side)
                d += team(r["reruns"][side] or old)-team(old)
            diffs.append(d)
        net = report["delta"]["net"]
        self.assertEqual(sum(diffs),net["total"])
        deleted = [(sum(diffs)-v)/(2*(len(diffs)-1)) for v in diffs]
        for label,f in (("minimum",min),("maximum",max)):
            value = net["leave_one"][label]
            self.assertEqual(value["mean"],round(f(deleted),7))
            self.assertEqual(f(deleted),deleted[value["dropped_seed"]-trial.FIRST])


if __name__=="__main__":
    unittest.main()
