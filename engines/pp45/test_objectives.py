"""Cross-check objective-specific Bellman values against full referee transitions."""
from dataclasses import replace
from fractions import Fraction
from random import Random
import unittest
from unittest.mock import patch

from engines.pp45 import solve, make_player
from pp45.belief import sample_hands
from pp45.engine import PASS, State, deal, legal, parse, plays
from pp45.endings import bomb_case
from pp45.oracle import one_card_values
from pp45.player import View


def referee(states, objective):
    """Independent slow tree, using State.play for settlement and information grouping."""
    def key(pair):
        net, wins = pair
        main = wins if objective == 'win' else net if objective == 'net' else net + 6*wins
        return main, wins if objective == 'net' else net
    answers = {}
    for action in states[0].actions():
        net, wins, live = 0, 0, []
        for state in states:
            after = state.play(action)
            if after.winner is None:
                (forced,) = after.actions()
                after = after.play(forced)
            if after.winner is None:
                live.append(after)
            else:
                net += after.scores[0]
                wins += after.winner == 0
        if live:
            continuation = max(referee(live, objective).values(), key=key)
            net += continuation[0]
            wins += continuation[1]
        answers[action] = net, wins
    return answers


class ExactObjectiveTests(unittest.TestCase):
    def test_bomb_lesson_prefers_different_actions(self):
        view = View.from_state(bomb_case())
        win, net, balanced = (solve(view, objective) for objective in ('win','net','balanced'))
        self.assertEqual(view.actions[win.choice].kind, 'four')
        self.assertEqual(view.actions[net.choice].kind, 'bomb')
        self.assertEqual(view.actions[balanced.choice].kind, 'bomb')
        chosen = next(a for a in net.actions if a.index == net.choice)
        self.assertEqual(chosen.net, Fraction(145,16))
        self.assertEqual(chosen.win, Fraction(5,16))
        self.assertEqual(next(a for a in balanced.actions if a.index==balanced.choice).utility, Fraction(127,16))
        self.assertEqual(len(net.actions), len(view.actions))
        self.assertEqual(make_player('net')(view), net.choice)

    def test_primary_ties_are_complete_and_secondary_breaks_them(self):
        hand = parse('3467')
        view = View(hand,1,0,None,(0,0),(),legal(hand,1))
        with patch('engines.pp45.objectives.exact_hands', return_value=(parse('3'),)):
            result = solve(view,'win')
        self.assertEqual(result.best_indices, tuple(a.index for a in result.actions if a.win==max(x.win for x in result.actions)))
        self.assertEqual(len(result.best_indices),len(result.actions))
        self.assertEqual(result.choice,min(result.best_indices))

    def test_no_hidden_world_strategy_fusion(self):
        hand = parse('33445678')
        v = View(hand,1,0,None,(0,0),(),legal(hand,1))
        with patch('engines.pp45.objectives.exact_hands',return_value=(parse('5'),parse('8'))):
            r = solve(v,'net')
        single = next(a for a in r.actions if a.move.kind=='single')
        self.assertEqual(single.net,Fraction(-1,2))

    def test_pending_bomb_is_settled_and_covered_correctly(self):
        target = next(a for a in plays(parse('5555')) if a.kind=='bomb')
        for hand,expected in [('3467',-14),('6666',11)]:
            own = parse(hand)
            view = View(own,1,0,target,(0,0),((1,target),),legal(own,1,target))
            r=solve(view,'net')
            self.assertTrue(all(a.net==expected for a in r.actions))
        # Secured bomb points are already constant and must not be re-added.
        view=View.from_state(bomb_case())
        self.assertEqual(solve(view,'net').actions,solve(replace(view,bombs=(8,2)),'net').actions)

    def test_generated_positions_match_independent_referee(self):
        checked = 0
        rng = Random(230812)
        for seed in range(890000001,890000161):
            s=deal(seed)
            while s.winner is None:
                v=View.from_state(s)
                if v.opp_n==1 and 2<=len(v.hand)<=7 and len(v.actions)>1:
                    possible=sample_hands(v.hand,1,v.history,v.seat)
                    states=[State((v.hand,h),target=v.target) for h in possible]
                    for objective in ('win','net','balanced'):
                        r=solve(v,objective)
                        reference=referee(states,objective)
                        for a in r.actions:
                            net,wins=reference[a.move]
                            self.assertEqual(a.net,Fraction(net,len(possible)))
                            self.assertEqual(a.win,Fraction(wins,len(possible)))
                        self.assertTrue(all(type(a.net) is Fraction for a in r.actions))
                    old=one_card_values(v.hand,possible,v.target)
                    self.assertTrue(all(abs(float(a.net)-old[a.move])<1e-12 for a in solve(v,'net').actions))
                    checked+=1
                    break
                s=s.play(rng.choice(s.actions()))
        self.assertGreaterEqual(checked,25)

    def test_invalid_objective_and_action_list(self):
        v=View.from_state(bomb_case())
        with self.assertRaises(ValueError):solve(v,'largest')
        with self.assertRaises(ValueError):make_player('largest')
        with self.assertRaises(ValueError):solve(replace(v,actions=v.actions[:1]))
        with self.assertRaises(ValueError):solve(replace(v,actions=()))


class EstimatedObjectiveTests(unittest.TestCase):
    def test_forced_action_needs_no_model_or_sampler(self):
        hand = parse('34')
        target = next(a for a in plays(parse('KK')) if a.kind=='pair')
        v = View(hand,2,0,target,(0,0),((1,target),),legal(hand,2,target))
        with patch('engines.pp45.objectives._models', side_effect=AssertionError('model should not load')):
            r=solve(v,'net')
        self.assertEqual(r.choice,0)
        self.assertEqual(r.method,'forced')
        self.assertIsNone(r.actions[0].utility)
        self.assertIsNone(r.as_dict()['actions'][0]['net']['value'])

    def test_empty_sampler_falls_back_without_fake_value(self):
        view=View.from_state(deal(890100002))
        with patch('gpu.sample_fast.sample_hands',return_value=()):
            r=solve(view,'balanced')
        self.assertEqual(r.method,'network-fallback')
        self.assertEqual(r.worlds,0)
        self.assertEqual(r.best_indices,())
        self.assertTrue(all(a.utility is None for a in r.actions))
        self.assertIn(r.choice,range(len(view.actions)))

    def test_opening_estimates_declared_objective_and_same_candidates(self):
        # This exercises the frozen root, common samples and native continuation.
        view=View.from_state(deal(890100001))
        reports=[solve(view,o) for o in ('win','net','balanced')]
        ids=[tuple(a.index for a in r.actions) for r in reports]
        self.assertEqual(ids[0],ids[1]);self.assertEqual(ids[1],ids[2])
        for r in reports:
            self.assertFalse(r.exact)
            self.assertGreater(r.worlds,0)
            self.assertIn(r.choice,r.best_indices)
            for a in r.actions:
                self.assertTrue(0<=a.win<=1)
                want=a.win if r.objective=='win' else a.net if r.objective=='net' else a.net+3*(2*a.win-1)
                self.assertEqual(a.utility,want)
        self.assertEqual([(a.net,a.win)for a in reports[0].actions],[(a.net,a.win)for a in reports[2].actions])
        for a in reports[0].actions:
            self.assertGreaterEqual(a.index,0)


if __name__=='__main__':unittest.main()
