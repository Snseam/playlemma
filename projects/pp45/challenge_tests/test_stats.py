from copy import deepcopy
import json
from math import comb
from random import Random
import unittest

from pp45.engine import deal
from challenge.stats import bootstrap, compare, sign_test, stats, verify


def synthetic(seed, win0=True, win1=True, score0=3, score1=4, shut=False):
    out=[]
    for seat,win,score in ((0,win0,score0),(1,win1,score1)):
        winner=seat if win else 1-seat
        left=[0,0]
        left[1-winner]=15 if shut else 3
        out.append(dict(seed=seed,seat=seat,first=seed%2,winner=winner,score=score,
                        left=left,bombs=[0,0]))
    return out


def played(seed,seat,offset=0):
    rng=Random(seed*17+seat+offset)
    s=deal(seed)
    first=s.turn
    steps=[]
    while s.winner is None:
        choice=rng.randrange(len(s.actions()))
        steps.append(choice)
        s=s.play(s.actions()[choice])
    return dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],
                left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps)


class StatisticsTests(unittest.TestCase):
    def test_exact_sign_test_and_ties(self):
        self.assertEqual(sign_test(0,0),1)
        self.assertEqual(sign_test(5,0),1/16)
        self.assertEqual(sign_test(0,5),1/16)
        self.assertEqual(sign_test(3,3),1)
        for a,b in ((8,3),(17,10),(30,2)):
            n=a+b
            self.assertAlmostEqual(sign_test(a,b),
                                   min(1,2*sum(comb(n,i) for i in range(min(a,b)+1))/2**n))
        with self.assertRaises(ValueError):
            sign_test(True,0)

    def test_bootstrap_is_reproducible_deal_level_histogram(self):
        self.assertEqual(bootstrap([2]*100),[2,2])
        self.assertEqual(bootstrap([0,1],draws=20000),[0,1])
        self.assertEqual(bootstrap([-.5,0,1],draws=1000),
                         bootstrap([1,-.5,0],draws=1000))
        for xs in ([],[float("nan")],[True]):
            with self.assertRaises(ValueError):
                bootstrap(xs)

    def test_swapped_games_are_one_unit(self):
        # Every pair contains one win and one loss, and exactly offset scores.
        pairs=[synthetic(i,True,False,30,-30) for i in range(20)]
        result=stats(pairs,draws=200)
        self.assertEqual(result["win_rate"]["ci95"],[.5,.5])
        self.assertEqual(result["net"]["ci95"],[0,0])
        self.assertEqual(result["sign"]["p_two_sided"],1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["initiative"]["first"]["games"],20)
        json.dumps(result,allow_nan=False)

    def test_pass_gate_is_strict_and_demands_both_intervals(self):
        good=stats([synthetic(i) for i in range(8)],draws=200)
        self.assertTrue(good["passed"])
        self.assertEqual(good["total_net"],56)
        negative=stats([synthetic(i,score0=-1,score1=-2) for i in range(8)],draws=200)
        self.assertFalse(negative["passed"])
        flat=stats([synthetic(i,True,False,30,4) for i in range(8)],draws=200)
        self.assertEqual(flat["win_rate"]["ci95"],[.5,.5])
        self.assertFalse(flat["passed"])

    def test_shutout_sensitivity_drops_the_entire_pair(self):
        rows=[synthetic(1,score0=30,score1=10,shut=True),
              synthetic(2,score0=-3,score1=1)]
        result=stats(rows,draws=200)
        tail=result["without_shutouts"]
        self.assertEqual((tail["deals"],tail["games"],tail["total_net"]),(1,2,-2))
        self.assertEqual(tail["net"]["mean"],-1)
        top=result["largest_pair"]
        self.assertEqual((top["seed"],top["net_contribution"],top["mean_without"]),(1,40,-1))
        all_shut=stats(rows[:1],draws=200)["without_shutouts"]
        self.assertEqual(all_shut["deals"],0)
        self.assertIsNone(all_shut["net"]["mean"])
        json.dumps(all_shut,allow_nan=False)

    def test_matched_method_comparison_is_order_invariant(self):
        a=[synthetic(i) for i in range(8)]
        b=[synthetic(i,False,False,-1,-1) for i in range(8)]
        d=compare(a,b[::-1],draws=200)
        self.assertEqual(d["win_rate"]["mean"],1)
        self.assertEqual(d["win_rate"]["ci95"],[1,1])
        self.assertEqual(d["net"]["mean"],4.5)
        with self.assertRaises(ValueError):
            compare(a,b[:-1])

    def test_replay_validates_every_move_and_final_settlement(self):
        pairs=[[played(seed,0),played(seed,1)] for seed in range(3711,3716)]
        valid=verify(pairs)
        self.assertEqual((valid["deals"],valid["games"]),(5,10))
        self.assertGreater(valid["forced"],0)
        self.assertEqual(valid["actions"],sum(len(g["steps"]) for p in pairs for g in p))
        for field,value in (("score",99),("bombs",[9,9]),("left",[0,1])):
            bad=deepcopy(pairs)
            bad[0][0][field]=value
            with self.assertRaises(ValueError):
                verify(bad)
        for change in ("bool","out_of_range","after_terminal","unfinished"):
            bad=deepcopy(pairs)
            steps=bad[0][0]["steps"]
            if change=="bool":steps[0]=True
            if change=="out_of_range":steps[0]=10**6
            if change=="after_terminal":steps.append(0)
            if change=="unfinished":steps.pop()
            with self.assertRaises(ValueError,msg=change):
                verify(bad)

    def test_schedule_rejects_duplicate_deals_and_seat_mismatch(self):
        for rows in ([],[synthetic(1),synthetic(1)],[[synthetic(1)[0]]]):
            with self.assertRaises(ValueError):
                stats(rows,draws=200)
        rows=[synthetic(1)]
        rows[0][1]["seat"]=0
        with self.assertRaises(ValueError):
            stats(rows,draws=200)


if __name__=="__main__":
    unittest.main()
