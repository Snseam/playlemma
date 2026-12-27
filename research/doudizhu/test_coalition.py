"""Check the exact solver with small exhaustive games and direct referee replays."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from math import comb
from random import Random
import unittest

from engines.doudizhu import endplay
from projects.doudizhu.rules import cards, PASS
from research.doudizhu.coalition import Game, Public
from research.doudizhu.equilibria import LOG, corpus, decode
from research.doudizhu.lesson import solve as solve_lesson
from research.doudizhu.minimax import matrix_game, maximize
from research.doudizhu.strategy import Continuation, draw, local_action


def replay(public, game, plans):
    wins = 0
    for state, weight in public.deals():
        while state.turn is not None:
            v = state.actor()
            team = int(v.seat != v.landlord)
            i = local_action(v, game.decisions[team], plans[team])
            state = state.step(i)
        if state.winner == public.landlord:
            wins += weight
    return wins


class Minimax(unittest.TestCase):
    def test_rectangular_mixed_game(self):
        v, x, y = matrix_game([[2, 0, 3], [0, 1, 4]])
        self.assertEqual(v, Fraction(2, 3))
        self.assertEqual(x, (Fraction(1, 3), Fraction(2, 3)))
        self.assertEqual(y, (*x, 0))
        self.assertEqual(draw(dict(enumerate(x)), lambda n: 0), 0)
        self.assertEqual(draw(dict(enumerate(x)), lambda n: n - 1), 1)

    def test_best_response_matches_exhaustive_assignment(self):
        rng = Random(94)
        for _ in range(40):
            sizes = [rng.randint(2, 3) for _ in range(5)]
            terms = Counter()
            for _ in range(30):
                indices = rng.sample(range(5), rng.randrange(5))
                terms[tuple((i, rng.randrange(sizes[i])) for i in indices)] += rng.randrange(10)
            value, plan = maximize(terms, sizes)

            def objective(p):
                return sum(w for c, w in terms.items() if all(p[i] == a for i, a in c))

            self.assertEqual(value, objective(plan))
            self.assertEqual(value, max(map(objective, product(*(range(n) for n in sizes)))))
        with self.assertRaises(OverflowError):
            maximize({((0, 0),): 1, ((0, 1),): 2}, [2], limit=1)


class Coalition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {seed: (p, g) for seed, _, p, g in corpus()}
        cls.records = {r["seed"]: r for r in map(json.loads, LOG.read_text().splitlines())}

    def test_physical_mass_and_referee(self):
        self.assertEqual(set(self.cases), set(self.records))
        self.assertEqual(len(self.cases), 18)
        for seed, (p, game) in self.cases.items():
            pool, reserved = p.pool()
            free = len(pool) - len(reserved)
            x, y = (p.counts[s] for s in range(3) if s != p.landlord)
            self.assertEqual(game.mass, comb(free, x) * comb(free - x, y))
            for state, _ in p.deals():
                self.assertEqual(Public.observe(state.actor()), p)
                self.assertLessEqual(Counter(reserved), Counter(state.hands[p.landlord]))
            mixed = decode(self.records[seed])
            expected = Fraction()
            for a, b in product(*mixed):
                wins = replay(p, game, (a, b))
                self.assertEqual(wins, game.payoff(a, b))
                expected += mixed[0][a] * mixed[1][b] * wins / game.mass
            self.assertEqual(expected, Fraction(self.records[seed]["landlord_value"]))

    def test_unpruned_full_matrix(self):
        p, pruned = self.cases[93000439]
        full = Game(p, prune=False)
        rows, cols = [list(product(*(range(n) for n in team))) for team in full.sizes]
        self.assertEqual((len(rows), len(cols)), (4, 8))
        value, *_ = matrix_game([[full.payoff(r, c) for c in cols] for r in rows])
        self.assertEqual(value / full.mass, pruned.solve()[0])
        self.assertEqual(full.solve()[0], pruned.solve()[0])
        with self.assertRaises(OverflowError):
            full.solve(rounds=0)

    def test_opening_is_fixed_by_public_prefix(self):
        public, game = self.cases[93000257]
        plan = Continuation()
        plan.observe(public)
        initial = plan.plans
        self.assertEqual(plan.value, Fraction(13, 30))
        corrected = []
        for view in game.decisions[1]:
            if (view.seat == 1 and len(view.history) == 56 and
                    cards(view.hand) == ["7", "9", "大王"]):
                corrected.append(view)
                self.assertEqual(view.actions[plan.choose(view)], PASS)
                self.assertEqual(cards(view.actions[endplay.choose(view)].cards), ["大王"])
        self.assertEqual(len(corrected), 1)
        plan.observe(Public.observe(corrected[0]))
        self.assertIs(plan.plans, initial)
        mixed = decode(self.records[93000257])
        self.assertEqual(game.bounds(*mixed), (plan.value, plan.value))
        self.assertEqual(self.records[93000257]["v41"]["gap"], "1/10")

    def test_teammate_lesson(self):
        self.assertEqual(solve_lesson(), [
            ("5", ["K", "A"], False, False),
            ("K", ["5", "A"], True, False),
            ("A", ["5", "K"], True, True),
        ])


if __name__ == "__main__":
    unittest.main()
