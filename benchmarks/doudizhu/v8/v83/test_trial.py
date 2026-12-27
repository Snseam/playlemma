"""Registration, full-inference selection, intervention branches and sparse evidence."""
from copy import deepcopy
import gzip
import json
import unittest
from unittest.mock import patch

from benchmarks.doudizhu.v8 import ceiling_eval, certified_audit
from benchmarks.doudizhu.v8.v83 import audit, trial


class Holdout(unittest.TestCase):
    def test_locked_schedule(self):
        trial.verify()
        primary, secondary = [set(range(first,first+n)) for first,n in trial.SCHEDULE.values()]
        self.assertEqual((len(primary),len(secondary)),(1024,512))
        self.assertFalse(primary & secondary)
        self.assertFalse((primary|secondary) & {86000670,86010752})

    def test_old_cases_only_exercise_inspector(self):
        for mode,seed,step in (("fixed",86000670,31),("bid123",86010752,43)):
            old=gzip.decompress((ceiling_eval.DIR/(mode+".jsonl.gz")).read_bytes())
            row=next(r for r in map(json.loads,old.splitlines()) if r["seed"]==seed)
            recorded=json.loads(gzip.decompress((certified_audit.HERE/(mode+".jsonl.gz")).read_bytes()))
            event=trial.inspect(seed,1,row["pair"][1])
            self.assertEqual(step,event["step"])
            self.assertEqual(recorded["proof"],json.loads(json.dumps(event["proof"])))
            self.assertEqual(recorded["new_index"],event["new"])
            self.assertEqual(recorded["old_index"],event["old"])

    def test_missing_full_replay_or_mislabelled_deal_is_rejected(self):
        path=trial.DIR/"bid123.jsonl.gz"
        rows=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()[:2]))
        telemetry=gzip.decompress((trial.DIR/"bid123.monitor.gz").read_bytes())
        first=rows[0]["seed"]
        def calculate(sample):
            return audit.evaluate("bid123",b"\n".join(json.dumps(x).encode() for x in sample),telemetry)
        with patch.dict(trial.SCHEDULE,{"bid123":(first,2)}):
            self.assertEqual(calculate(rows)["stats"]["full_reruns"],4)
            with self.assertRaises(ValueError):
                calculate(rows[::-1])
            with self.assertRaises(ValueError):
                calculate(rows[:1])
            bad=deepcopy(rows)
            bad[0]["reruns"][1]=None
            with self.assertRaises(ValueError):
                calculate(bad)
            bad=deepcopy(rows)
            bad[0]["control"][0]["scores"][0]+=1
            with self.assertRaises(ValueError):
                calculate(bad)

    def test_empty_flip_series_is_not_equivalence(self):
        for n in (512,1024):
            upper=audit.zero_event_bound(n)
            self.assertGreater(upper,0)
            self.assertAlmostEqual((1-upper)**n,.05)


if __name__=="__main__":
    unittest.main()
