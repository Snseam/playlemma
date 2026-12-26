"""Validate full-game conditional roots and exact information-set evaluation."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import unittest
from pp45.engine import DECK, State, deal, remove
from phase2.public_endings import PublicTree, candidate_compatible, from_public, joint_worlds, verify


class PublicEndingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=Path(__file__).resolve().parents[1]/'phase2_data/public_endings.json'
        cls.data=json.loads(cls.path.read_text())
        cls.case=cls.data['cases'][0]
        cls.tree=PublicTree(cls.case['public'])

    def test_root_worlds_replay_the_original_full_15_card_game(self):
        t=self.tree
        own_types,opponent_types=set(),set()
        for n,(root,_) in enumerate(t.roots):
            current=t.states[root]
            own_types.add(current.hands[0]);opponent_types.add(current.hands[1])
            if n%37:continue
            initial=[]
            for p in (0,1):
                played=tuple(c for actor,m in current.history if actor==p for c in m.cards)
                initial.append(tuple(sorted(current.hands[p]+played)))
            self.assertEqual(tuple(map(len,initial)),(15,15))
            self.assertLessEqual(Counter(initial[0]+initial[1]),Counter(DECK))
            s=State(tuple(initial),turn=current.history[0][0])
            for p,m in current.history:
                self.assertEqual(s.turn,p)
                s=s.play(m)
            self.assertEqual(s,current)
        self.assertGreater(len(own_types),1)
        self.assertGreater(len(opponent_types),1)

    def test_joint_weights_match_physical_subset_enumeration(self):
        public=self.case['public'];n0,n1=public['counts']
        self.assertEqual((n0,n1),(2,2))
        original=self.tree.states[self.tree.roots[0][0]]
        stock=remove(DECK,tuple(c for _,m in original.history for c in m.cards))
        weights=Counter();sizes=tuple(public['counts']);history=original.history
        for left in combinations(range(len(stock)),n0):
            h0=tuple(stock[i] for i in left)
            if not candidate_compatible(h0,0,sizes,history):continue
            remaining=[i for i in range(len(stock)) if i not in left]
            for right in combinations(remaining,n1):
                h1=tuple(stock[i] for i in right)
                if candidate_compatible(h1,1,sizes,history):weights[h0,h1]+=1
        worlds,_=joint_worlds(public,10000)
        self.assertEqual(dict(worlds),dict(weights))
        self.assertAlmostEqual(sum(p for _,p in self.tree.roots),1)

    def test_strategy_called_once_per_nonforced_information_set(self):
        t=self.tree;visits=[]
        p=t.policy(chooser=lambda v:(visits.append(v) or 0))
        self.assertEqual(len(visits),sum(len(a)>1 for a in t.actions))
        self.assertTrue(any(len(g)>1 for i,g in enumerate(t.groups) if len(t.actions[i])>1))
        result=t.evaluate(p)
        self.assertLessEqual(result['lower'],result['value'])
        self.assertLessEqual(result['value'],result['upper'])

    def test_no_selection_by_policy_outcome_and_zero_values_retained(self):
        self.assertFalse(self.data['selection']['policy_result_filter'])
        for row in self.data['selection']['scan']:
            if row.get('selected'):self.assertNotIn('nash_conv',row)
        self.assertEqual(len(self.data['cases']),self.data['selection']['target'])
        self.assertTrue(any(c['policies']['v2max']['nash_conv']==0 for c in self.data['cases']))
        self.assertTrue(all(c['policies']['v4']['rational']['nash_conv']=='0' for c in self.data['cases']))

    def test_rejects_public_turn_and_bomb_ledger_inconsistencies(self):
        for field,value in (("turn",1-self.case['public']['turn']),("bombs",[999,999])):
            malformed=dict(self.case['public']);malformed[field]=value
            with self.assertRaises(ValueError):joint_worlds(malformed)

    def test_archived_all_checkpoint_scores_recompute(self):
        reports=verify(self.path)
        self.assertEqual(len(reports),len(self.data['cases']))
        self.assertTrue(all('v2max' in r['policies'] and 'v4' in r['policies'] for r in reports))


if __name__=='__main__':unittest.main()
