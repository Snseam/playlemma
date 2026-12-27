"""Regression, physical replay and independent accounting of archived DDZ54 deals."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import gzip
import json
import unittest
from unittest.mock import patch

from benchmarks.doudizhu.v8.v84 import audit, diagnose, pilot, search, trial
from projects.doudizhu.rules import deal


def raw(name):
    return gzip.decompress((trial.DIR/(name+".gz")).read_bytes())


class Development(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = {r["seed"]:r for r in map(json.loads,raw("games.jsonl").splitlines())}
        cls.pairs = {r["seed"]:r for r in map(json.loads,raw("pairs.jsonl").splitlines())}

    def test_protocol_checkpoint_and_disjoint_seeds(self):
        trial.verify()
        self.assertEqual(list(self.games),list(range(trial.FIRST,trial.FIRST+trial.N)))
        for start,n in trial.previous.SCHEDULE.values():
            self.assertTrue(self.games.keys().isdisjoint(range(start,start+n)))
        for name in audit.CHECKPOINT:
            data = raw(name)
            audit.checkpoint(name,data)
            with self.assertRaises(ValueError):
                audit.checkpoint(name,data.replace(b":",b" ",1))

    def test_witness_sets_match_exhaustive_small_pools(self):
        self.assertEqual(pilot.check(),json.loads((trial.DIR/"pilot.json").read_bytes()))

    def test_reachable_alternate_and_shared_forced_exit(self):
        r = self.games[88000111]
        g, event = r["control"][0], r["events"][0][-1]
        state = deal(r["seed"])
        for i in g["bids"]+g["actions"][:event["step"]]:
            state = state.step(i)
        alternate = audit.substitute(state)
        self.assertNotEqual(state.hands,alternate.hands)
        proof = search.certificate(state.actor())
        self.assertEqual(proof,search.certificate(alternate.actor()))
        w, hypothesis, scores = proof
        self.assertNotEqual(state.hands,hypothesis.hands)
        audit.replay_prefix(hypothesis)
        self.assertEqual(w.finish,event["new"])
        self.assertEqual(set(scores),set(range(len(state.actions()))))
        for i, routes in scores.items():
            self.assertTrue(routes)
            self.assertTrue(all(x>0 if i==w.finish else x<0 for x in routes))
        with self.assertRaises(ValueError):
            audit.replay_prefix(replace(hypothesis,bottom=()))

    def test_tampered_witness_or_missing_rerun_rejected(self):
        seed = 88000111
        for case in ("bad_trump","missing"):
            r = deepcopy(self.games[seed])
            if case=="bad_trump":
                r["events"][0][-1]["witness"]["owner"] = -1
            else:
                r["reruns"][0] = None
            with patch.multiple(trial,FIRST=seed,N=1,FULL=0):
                with self.assertRaisesRegex(ValueError,"incorrect opportunity|full inference"):
                    audit.evaluate(json.dumps(r).encode(),raw("monitor.jsonl"))

    def test_spring_interaction_counted_once(self):
        for sign in (1,-1):
            parts = diagnose.parts(sign,2,2,True)
            self.assertEqual([parts[k] for k in diagnose.PARTS],[sign*x for x in (4,12,16,32)])
        self.assertEqual(diagnose.classify(12,-12),"split_cancel")
        self.assertEqual(diagnose.classify(-24,12),"split_cost")
        self.assertEqual(diagnose.classify(24,-12),"split_gain")
        with self.assertRaises(ValueError):
            diagnose.classify(0,12)

    def test_signed_sums_from_seat_scores(self):
        self.assertEqual(list(self.pairs),list(self.games))
        for seed,r in self.pairs.items():
            a,b = self.games[seed]["control"]
            if a["landlord"] is None:
                self.assertEqual(r["group"],"draw")
                continue
            ll = a["landlord"]
            result = a["scores"][ll]+sum(x for j,x in enumerate(b["scores"]) if j!=ll)
            self.assertEqual(result,r["net"])
            self.assertEqual(result,r["base"]+r["bomb"]+r["spring"])
        self.assertEqual(self.pairs[88000286]["net"],-72)
        self.assertEqual(self.pairs[88000441]["net"],-60)

    def test_first_difference_can_be_verified_without_a_new_game(self):
        stats = Counter()
        for r in self.pairs.values():
            f = r["first"]
            if f and f["reason"]=="win_advisor" and f["context"]=="opponent":
                stats.update(deals=1,net=r["net"])
            if any(m["by"]=="candidate" for leg in r["legs"] for m in leg["delayed"]):
                self.assertEqual(r["group"],"split_cancel")
        self.assertEqual(stats,dict(deals=63,net=-174))


if __name__=="__main__":
    unittest.main()
