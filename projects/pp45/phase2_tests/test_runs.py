import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pp45.arena import save
from phase2.matches import describe, match, plan
from phase2.verify_runs import read_pairs, replay_record, verify_local


class SavedRunTests(unittest.TestCase):
    def setUp(self):
        self.seed=931501
        self.players=("style0","style1")
        self.record=match(self.seed,*self.players)

    def test_complete_referee_and_policy_replay(self):
        result,calls=replay_record(self.record,self.seed,self.players,recompute=True)
        self.assertFalse(calls)
        self.assertEqual(result["moves"],len(self.record["steps"]))
        self.assertEqual(result["local"],result["recomputed"])
        self.assertEqual(result["moves"],result["forced"]+result["local"])

    def test_tampered_score_and_noninteger_actions_fail(self):
        changed=copy.deepcopy(self.record)
        changed["scores"][0]+=1
        with self.assertRaisesRegex(ValueError,"score"):
            replay_record(changed,self.seed,self.players)
        for index in (True,-1,100000,"0"):
            changed=copy.deepcopy(self.record)
            changed["steps"][0][0]=index
            with self.assertRaisesRegex(ValueError,"choice"):
                replay_record(changed,self.seed,self.players)

    def test_incomplete_or_extended_games_fail(self):
        changed=copy.deepcopy(self.record)
        changed["steps"].pop()
        with self.assertRaisesRegex(ValueError,"unfinished"):
            replay_record(changed,self.seed,self.players)
        changed=copy.deepcopy(self.record)
        changed["steps"].append([0,"forced"])
        with self.assertRaisesRegex(ValueError,"ended"):
            replay_record(changed,self.seed,self.players)

    def test_schedule_and_source_claims_are_checked(self):
        with self.assertRaisesRegex(ValueError,"schedule"):
            replay_record(self.record,self.seed+1,self.players)
        with self.assertRaisesRegex(ValueError,"schedule"):
            replay_record(self.record,self.seed,self.players[::-1])
        changed=copy.deepcopy(self.record)
        changed["steps"][0][1]="invented"
        with self.assertRaises(ValueError):
            replay_record(changed,self.seed,self.players)
        changed=copy.deepcopy(self.record)
        changed["winner"]=bool(changed["winner"])
        with self.assertRaisesRegex(ValueError,"score"):
            replay_record(changed,self.seed,self.players)

    def test_codex_rows_require_explicit_valid_references(self):
        changed=copy.deepcopy(self.record)
        # A two-field remote choice is rejected, even if its move is legal.
        with self.assertRaisesRegex(ValueError,"Codex row"):
            replay_record(changed,self.seed,self.players,remote="style0")

    def test_frozen_plan_and_complete_pair_statistics(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            rows=[match(self.seed,*self.players),match(self.seed,*self.players[::-1])]
            cfg=plan(*self.players,self.seed,1)
            save(root/"plan.json",cfg)
            (root/"games.jsonl").write_text(json.dumps(rows)+"\n")
            save(root/"summary.json",describe(rows,*self.players))
            result=verify_local(root,sample_pairs=1)
            self.assertEqual(result["counts"]["games"],2)
            self.assertGreater(result["counts"]["recomputed"],0)
            forged_summary=describe(rows,*self.players)
            forged_summary["wins"]+=1
            save(root/"summary.json",forged_summary)
            with self.assertRaisesRegex(ValueError,"statistics"):
                verify_local(root,sample_pairs=0)
            save(root/"summary.json",describe(rows,*self.players))
            forged=copy.deepcopy(cfg)
            key=next(iter(forged["sha256"]))
            forged["sha256"][key]="0"*64
            save(root/"plan.json",forged)
            with self.assertRaisesRegex(ValueError,"hash"):
                verify_local(root,sample_pairs=0)
            save(root/"plan.json",cfg)
            (root/"games.jsonl").write_text(json.dumps(rows[:1])+"\n")
            with self.assertRaisesRegex(ValueError,"pair"):
                verify_local(root,sample_pairs=0)

    def test_duplicate_json_fields_are_rejected(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"games.jsonl"
            path.write_text('[{"seed":1,"seed":2},{}]\n')
            with self.assertRaisesRegex(ValueError,"duplicate"):
                read_pairs(path)


if __name__=="__main__":
    unittest.main()
