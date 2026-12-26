"""Independent exact-response, hidden-information and solver checks."""
from itertools import product
from pathlib import Path
import json
import unittest
from phase2.smallgame import GameTree, MLP, cfr, external, matched, verify


class SmallGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree=GameTree()

    def test_chance_deals_have_correct_physical_multiplicities(self):
        t=self.tree
        self.assertAlmostEqual(sum(p for _,p in t.roots),1)
        self.assertEqual(len(t.roots),216)
        # The root own-hand distribution includes multiplicity of 333 and 334.
        counts={}
        for root,p in t.roots:
            key=t.keys[t.nodes[root].info]
            if key[0]==0:
                counts[key[1]]=counts.get(key[1],0)+p
        self.assertAlmostEqual(counts[(3,3,3)],1/112)
        self.assertAlmostEqual(counts[(3,3,4)],6/112)

    def test_hidden_worlds_share_one_information_set(self):
        t=self.tree
        merged=[g for g in t.groups if len(g)>1 and len(t.nodes[g[0]].children)>1]
        self.assertGreater(len(merged),10)
        for group in merged:
            self.assertEqual(len({t.nodes[i].info for i in group}),1)
            self.assertEqual(len({t.nodes[i].depth for i in group}),1)
        value,policy=t.response(t.uniform(),0)
        self.assertGreater(value,0)
        self.assertTrue(all(sum(p)==1 and max(p)==1 for i,p in enumerate(policy) if t.owners[i]==0))

    def test_exact_response_matches_exhaustive_pure_policies(self):
        # 6 genuine binary choices per responder. Enumerate every legal pure
        # information-set policy, not one move separately for each hidden deal.
        t=GameTree('33456',hand=2)
        base=t.uniform()
        for player in (0,1):
            infos=[i for i,a in enumerate(t.actions) if t.owners[i]==player and len(a)>1]
            self.assertLess(len(infos),10)
            values=[]
            for actions in product(*(range(len(t.actions[i])) for i in infos)):
                p=[row[:] for row in base]
                for info,choice in zip(infos,actions):
                    p[info]=[float(i==choice) for i in range(len(t.actions[info]))]
                v=t.values(p)
                values.append(sum(w*v[r] for r,w in t.roots))
            expected=(max if player==0 else min)(values)
            self.assertAlmostEqual(t.response(base,player)[0],expected,places=12)

    def test_full_tree_cfr_and_sampled_cfr_reduce_exploitability(self):
        t=self.tree
        baseline=t.evaluate(t.uniform())['exploitability']
        policy,curve=cfr(t,(1,10,50))
        self.assertEqual(curve[0]['exploitability'],baseline)
        self.assertLess(curve[-1]['exploitability'],.03)
        policy,curve=external(t,(100,2000))
        self.assertLess(curve[-1]['exploitability'],.05)
        self.assertTrue(all(r['lower']<=r['value']<=r['upper'] for r in curve))

    def test_mlp_inference_uses_saved_weights_without_numpy(self):
        m=MLP([2,3],3,hidden=3)
        m.present={0}
        m.input[0]=[1,0,-1]
        m.output=[[1,0,0],[0,0,0],[0,1,0]]
        self.assertGreater(m.predict(0)[0],0)
        self.assertLess(m.predict(0)[1],0)
        self.assertEqual(m.predict(1),[0,0,0])
        self.assertEqual(MLP.restore(m.dump()).predict(0),m.predict(0))

    def test_saved_network_and_tables_recompute_exact_scores(self):
        path=Path(__file__).resolve().parents[1]/'phase2_data'/'smallgame.json'
        result=verify(path)
        self.assertLess(result['cfr']['exploitability'],.001)
        self.assertLess(result['mccfr']['exploitability'],.005)
        self.assertLess(result['deep_cfr']['exploitability'],.01)


if __name__=='__main__':unittest.main()
