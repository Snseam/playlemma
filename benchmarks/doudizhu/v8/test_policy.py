from copy import deepcopy
import gzip
import json
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.doudizhu import championship, hyper
from benchmarks.doudizhu.open_weights import CACHE
from benchmarks.doudizhu.test_v7 import synthetic_view
from benchmarks.doudizhu.v8 import base_match, ceiling, ceiling_dev, ceiling_eval, certified
from benchmarks.doudizhu.v8 import contribution, diagnose, guarded, league, policy, sensitivity
from dataclasses import replace
from projects.doudizhu.rules import PASS, ROCKET, deal, settle
from research.doudizhu.trump_witness import evidence, verify, worlds
from research.doudizhu.net_lesson import position
from research.doudizhu.net_v81 import decide


class AdviserTests(unittest.TestCase):
    def test_bombs_and_rocket_cannot_be_forced_or_cancelled(self):
        v = synthetic_view("3333JQQQQXY")
        scores = np.zeros(134)
        scores[8] = 1  # J
        for code in (67, 76, 124):
            with patch.object(policy, "proposal", return_value=code):
                self.assertIsNone(guarded.review(scores, v))
            scores[code] = 2
            with patch.object(policy, "proposal", return_value=8):
                self.assertIsNone(guarded.review(scores, v))
            scores[code] = 0
        with patch.object(policy,"proposal",return_value=9):
            self.assertEqual(guarded.review(scores, v),9)

    def test_near_tie_only_and_fp_score_floor(self):
        v = synthetic_view("345")
        scores = np.zeros(134)
        scores[0],scores[2]=1,-3
        probs = np.array([[.35,.0,.0,.1,.55,0.,0.,0.],[.25,.0,.0,.1,.65,0.,0.,0.]])
        score = np.array([-4,-3,-2,-1,1,2,3,4])
        def propose():
            with patch.object(policy.fpdou, "weights", return_value=(score,)), patch.object(
                    policy.fpdou, "logits", return_value=np.log(probs+1e-8)):
                return policy.proposal(scores, v)
        self.assertEqual(propose(),1)
        probs[0] = [0,0,0,.45,0,0,0,.55]
        self.assertIsNone(propose())
        scores[0] = 3
        with patch.object(policy.fpdou, "inputs", side_effect=AssertionError):
            self.assertIsNone(policy.proposal(scores, v))

    def test_development_reuse_verified(self):
        report = json.loads((league.HERE/"v81dev_audit.json").read_text())
        raw = gzip.decompress((league.HERE/"v81dev.jsonl.gz").read_bytes())
        self.assertEqual(diagnose.compare(raw,83001001,256), report["audit"])
        prior = gzip.decompress((league.HERE/"v8dev.jsonl.gz").read_bytes())
        reused = 0
        for a,b in zip(map(json.loads,prior.splitlines()),map(json.loads,raw.splitlines()),strict=True):
            self.assertEqual(a["control"], b["control"])
            for old,new in zip(a["test"], b["test"],strict=True):
                if not old["overrides"].get("win_advisor"):
                    reused += 1
                    self.assertEqual(old,new)
        self.assertEqual(reused,report["reused"])

    @unittest.skipUnless((CACHE/"hd-net.pt").is_file() and (CACHE/"fpdou.zip").is_file(),
                         "optional public weights unavailable")
    def test_rerun_development_counterexample(self):
        # The former early bomb cost 64 team points on this development trajectory.
        with patch.object(championship.v7,"Policy",new=guarded.Policy):
            rec = championship.match(83001010, "ResNet", 1)
        expected = json.loads(gzip.decompress((league.HERE/"v81dev.jsonl.gz").read_bytes()).splitlines()[9])
        wanted = expected["test"][1]
        rec["time_ns"] = wanted["time_ns"]
        self.assertEqual(rec, wanted)
        self.assertEqual(-rec["scores"][rec["landlord"]], 32)

    def test_incomplete_and_out_of_order_trials_rejected(self):
        league.verify()
        primary = league.tasks("primary")
        transfer = league.tasks("transfer")
        self.assertEqual(len(primary),4096)
        self.assertEqual(len(transfer),4096)
        self.assertFalse(set(s for s,r in primary) & set(s for s,r in transfer))
        first = dict(seed=primary[0][0],rival=primary[0][1],pair=[{},{}])
        league.validate("primary",[first],0,False)
        with self.assertRaises(ValueError):
            league.validate("primary",[first,deepcopy(first)],0,False)
        with self.assertRaises(ValueError):
            league.validate("primary",[{**first,"pair":[{}]}],0,False)
        with self.assertRaises(ValueError):
            league.validate("primary",[{**first,"seed":82000001}],0,False)

    def test_pair_not_leg_is_unit_for_sensitivity(self):
        summary = sensitivity.summarize([(32, -16), (2, 2), (-4, 4), (2, 4)])
        self.assertEqual(summary["sign_p"], .5)
        self.assertEqual(summary["largest_favorable_sum"], 16)
        self.assertAlmostEqual(summary["without_one_best_pair_net"]["mean"], 10/6)
        self.assertEqual(summary["wins"], 6)

    def test_score_lesson_exposes_a_real_v81_counterexample(self):
        state = position()
        v = state.actor()
        self.assertNotEqual(v.actions[decide(v)],PASS)
        self.assertEqual(v.actions[decide(v)].cards,v.hand)
        self.assertEqual(ceiling.constraints(v),((0,),"handoff"))
        self.assertEqual(ceiling.constraints(replace(v,bottom=())),(None,"defer"))
        ally = state.step(0).actor()
        self.assertEqual(ceiling.constraints(ally),((ally.actions.index(ROCKET),),"finish"))

    def test_new_counterfactual_matches_development_trajectories(self):
        for mode in base_match.FIRST:
            path = base_match.DIR / (mode+".jsonl.gz")
            original = {r["seed"]:r for r in map(json.loads,gzip.decompress(path.read_bytes()).splitlines())}
            data = gzip.decompress((ceiling_dev.HERE/(mode+"-dev.jsonl.gz")).read_bytes())
            for seed,side,g in map(json.loads,data.splitlines()):
                row = deepcopy(original[seed])
                row["pair"][side] = g
                wanted = original[seed]["pair"][side]["actions"]
                change = ceiling_eval.divergence(row,side)
                if change is None:
                    self.assertEqual(g["actions"],wanted)
                else:
                    at, action = change
                    self.assertEqual(g["actions"][:at]+[action],wanted[:at+1])
                    self.assertNotEqual(g["actions"][at],action)

    def test_worst_case_finish_same_action_in_all_hidden_deals(self):
        for mode, seed, step, expected, n, net in (
                ("bid123",86010752,43,5,31,6),("fixed",86000670,31,1,37,2)):
            logs = gzip.decompress((ceiling_eval.DIR/(mode+".jsonl.gz")).read_bytes())
            row = next(r for r in map(json.loads,logs.splitlines()) if r["seed"]==seed)
            state = deal(seed)
            record = row["pair"][1]
            for i in record["bids"]+record["actions"][:step]:
                state=state.step(i)
            view=state.actor()
            action=certified.guard(view)
            self.assertNotEqual(action,record["actions"][step])
            proposals=list(evidence(view))
            self.assertEqual(len(proposals),expected)
            for proof, world, _ in proposals:
                values=verify(world,proof)
                self.assertEqual(values[action],[net])
                self.assertTrue(all(max(v)<0 for i,v in values.items() if i!=action))
            states,_=worlds(view)
            self.assertEqual(len(states),n)
            for world in states.values():
                self.assertEqual(world.actor(),view)
                self.assertEqual(certified.guard(world.actor()),action)
                self.assertEqual(-settle(world.step(action))["scores"][view.landlord],net)

    def test_raw_bid_and_play_replay_rejects_different_contract(self):
        for mode in base_match.FIRST:
            path = base_match.DIR / (mode+".jsonl.gz")
            row = json.loads(gzip.decompress(path.read_bytes()).splitlines()[0])
            record = row["pair"][0]
            self.assertEqual(base_match.leg(row["seed"],0,mode,record),record)
            with self.assertRaises(ValueError):
                base_match.leg(row["seed"],0,mode,{**record,"bid":99})

    def test_counterfactual_counts_include_unchanged_deals(self):
        prior = gzip.decompress((league.HERE/"v81dev.jsonl.gz").read_bytes())
        games = [json.loads(line) for line in prior.splitlines()]
        rows = [dict(seed=g["seed"],pair=g["test"]) for g in games]
        records = [json.dumps(dict(seed=g["seed"],side=i,game=g["control"][i]))
                   for g in games for i in range(2) if g["test"][i]["overrides"].get("win_advisor")]
        result = contribution.compare(rows, "\n".join(records).encode())
        dev = json.loads((league.HERE/"v81dev_audit.json").read_bytes())["audit"]
        for key in ("delta_wp", "delta_net"):
            self.assertEqual(result[key], dev[key])
        self.assertEqual(result["replayed"] + result["unchanged"], 512)
        with self.assertRaises(ValueError):
            contribution.compare(rows, "\n".join(records[:-1]).encode())


if __name__ == "__main__":
    unittest.main()
