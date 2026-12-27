"""Score-optimal plans, observation reconstruction and independent terminal checks."""
from fractions import Fraction
from itertools import product
import json
from math import prod
from types import SimpleNamespace
import unittest

from projects.doudizhu.rules import PASS, ROCKET, State, deal, parse, settle
from research.doudizhu.coalition import Public
from research.doudizhu.four_cards import solve as solve_four
from research.doudizhu.minimax import matrix_game
from research.doudizhu.net_archive import LOG, certify
from research.doudizhu.net_cases import cases, traces
from research.doudizhu.net_equilibrium import NetGame
from research.doudizhu.net_lesson import lesson, position
from research.doudizhu.net_play import NetContinuation
from research.doudizhu.net_v81 import previous


class NetTests(unittest.TestCase):
    def test_complete_deal_rocket_changes_optimal_move(self):
        state = position()
        v = state.actor()
        public = Public.observe(v)
        self.assertEqual(v.hand,parse("A"))
        self.assertEqual(public.pool(),(parse("3AXY"),parse("3")))
        self.assertEqual(lesson(),dict(worlds=3,landlord_net=Fraction(-8,3),
                         pass_probability=1,finish=2,pass_to_rocket=4))
        plan = NetContinuation(public)
        self.assertEqual(v.actions[plan.choose(v)],PASS)
        other = state.step(plan.choose(v)).actor()
        self.assertEqual(other.actions[plan.choose(other)],ROCKET)

    def test_singleton_theorem_on_both_sides(self):
        from dataclasses import replace
        public = Public.observe(position().actor())
        # Keep the public remainder. Vary only the distribution of hand sizes
        # and the seat holding the larger hand in this synthetic small game.
        for counts in ((1,1,2),(1,2,1),(2,1,1)):
            case = replace(public,counts=counts,bottom=())
            game = NetGame(case)
            value, plans = solve_four(case,game)
            self.assertEqual(list(map(len,plans)),[1,1])
            self.assertEqual(value,game.solve()[0])
            self.assertEqual(game.replay(case,plans),value)
            self.assertEqual(game.bounds(*plans),(value,value))
        with self.assertRaises(ValueError):
            solve_four(replace(public,counts=(2,2,1)))

    def test_referee_scores_including_spring_multipliers(self):
        # Test isolated terminal branches, independent of the sampling frame.
        for first, second, expected in (("XY","4",24),("34","A",-12)):
            state = State((parse(first),parse(second),parse("K")),(),0,
                          bid=3,bidder=0,landlord=0)
            if first == "XY":
                terminal = state.step(state.actions().index(ROCKET))
            else:
                terminal = state.step(0).step(1)
            self.assertEqual(settle(terminal)["scores"][0], expected)
            one = SimpleNamespace(deals=lambda: [(terminal,2)])
            game = NetGame(one)
            value, mix, _ = game.solve()
            self.assertEqual(value,expected)
            self.assertEqual(game.replay(one,mix),expected)

    def test_enumerate_every_plan_against_referee(self):
        case = next(x for x in cases() if x[0] == 84000455)
        public = case[-1]
        game = NetGame(public)
        self.assertLessEqual(prod(prod(d) for d in game.sizes), 256)
        rows, cols = [list(product(*(range(n) for n in team))) for team in game.sizes]
        matrix = []
        for a in rows:
            row = []
            for b in cols:
                score = 0
                for state, weight in public.deals():
                    while state.turn is not None:
                        v = state.actor()
                        team = int(v.seat != v.landlord)
                        move = 0 if len(v.actions)==1 else (a,b)[team][game.decisions[team][v]]
                        state = state.step(move)
                    score += settle(state)["scores"][public.landlord]*weight
                row.append(score+game.physical*game.bound)
                self.assertEqual(game.payoff(a,b),row[-1])
            matrix.append(row)
        target = matrix_game(matrix)[0] / game.physical - game.bound
        self.assertEqual(target,Fraction(-14,15))
        self.assertEqual(game.solve()[0],target)
        record = next(r for r in map(json.loads,LOG.read_bytes().splitlines()) if r["seed"]==case[0])
        self.assertEqual(certify(case,record),record)
        with self.assertRaises(ArithmeticError):
            certify(case,{**record,"landlord_net":"0"})
        with self.assertRaises(OverflowError):
            game.solve(rounds=0)

    def test_local_memory_recovers_prior_observation_and_action(self):
        checked = 0
        for seed,side,actions in traces():
            if seed >= 84000017:
                break
            state = deal(seed)
            while state.landlord is None:
                state = state.step(int(state.turn==seed%3))
            prior = {}
            for index in actions:
                v = state.actor()
                self.assertEqual(previous(v),prior.get(v.seat))
                prior[v.seat] = (v,index)
                state = state.step(index)
                checked += 1
        self.assertEqual(checked,919)


if __name__ == "__main__":
    unittest.main()
