"""Run with unittest discover -s research/pp45. No training or NumPy required."""
from fractions import Fraction as F
from itertools import product
import json
import unittest

import experiment as ex


def decisions(roots):
    """Collect distinct decision points using only the acting player's view."""
    pending = list(roots)
    views = set()
    while pending:
        s = pending.pop()
        if len(s.actions()) > 1:
            views.add(ex.View.from_state(s))
        pending.extend(s.play(m) for m in s.actions())
    return views


def brute_force(roots, views, player):
    """Enumerate every pure strategy of one seat against uniform play."""
    infos = [v for v in views if v.seat == player]

    def value(s):
        if s.winner is not None:
            return F(s.scores[0])
        v = ex.View.from_state(s)
        if v in strategy:
            return value(s.play(strategy[v]))
        return sum(value(s.play(m)) for m in s.actions()) / len(s.actions())

    scores = []
    for moves in product(*(v.actions for v in infos)):
        strategy = dict(zip(infos, moves))
        scores.append(sum(w * value(s) for s, w in roots.items()) / sum(roots.values()))
    return (max if player == 0 else min)(scores)


class FixedLeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = json.loads((ex.HERE / 'profiles.json').read_text(encoding='utf8'))
        cls.report = ex.run(cls.profiles)

    def test_both_decks_and_exact_replay(self):
        self.assertEqual(ex.render(self.report), (ex.HERE / 'results.json').read_text(encoding='utf8'))
        self.assertEqual(len(self.profiles), 28)
        main, larger = (self.report['opening'][deck] for deck in ('33344567', '3333445567'))
        self.assertEqual((main['physical_deals'], larger['physical_deals']), (560, 3150))
        self.assertEqual((main['net']['rank_deals'], larger['net']['rank_deals']), (108, 199))
        self.assertEqual(main['net']['value'], F(543, 280))
        self.assertEqual(main['win']['value'], F(17, 20))
        # A four-card bomb finishes immediately for +4 and its +10 bonus.
        self.assertEqual(larger['net']['by_hand']['3333']['first'], 14)

    def test_paired_seats_and_multiplicities(self):
        for deck in self.report['opening'].values():
            for goal in ('win', 'net'):
                data = deck[goal]
                for group in ('by_hand', 'by_shape') if 'by_shape' in data else ('by_hand',):
                    rows = data[group].values()
                    self.assertEqual(sum(r['deals'] for r in rows), deck['physical_deals'])
                    first, second = (sum(r['deals'] * r[k] for r in rows) / deck['physical_deals']
                                     for k in ('first', 'second'))
                    self.assertEqual(first, data['value'])
                    self.assertEqual(first + second, int(goal == 'win'))
        hands = self.report['opening']['33344567']['net']['by_hand']
        self.assertEqual((hands['333']['deals'], hands['334']['deals']), (10, 60))

    def test_posterior_and_switch_keep_identical_private_ranges(self):
        events = ex.prefixes(ex.deals())
        self.assertEqual(set(events), {'33', '44', '4', '5', '6', '7'})
        self.assertEqual(self.report['control']['pass_probability'], F(125, 336))
        # Every hand with a 7 can lead it. 210 physical deals contain it
        # in seat 0 and each of their opening hands has three legal choices.
        self.assertEqual(sum(events['7'].values()), 70)
        for hands in events.values():
            for leader in (0, 1):
                roots = ex.restart(hands, leader)
                self.assertEqual({s.hands: F(w, sum(roots.values())) for s, w in roots.items()},
                                 {h: w / sum(hands.values()) for h, w in hands.items()})
                self.assertTrue(all(s.turn == leader and s.target is None for s in roots))
        self.assertEqual(self.report['control']['net']['gap'], F(2221, 625))
        self.assertEqual(self.report['control']['win']['gap'], F(439, 625))

    def test_response_is_not_allowed_to_peek(self):
        # Two equally probable hidden hands require different leading moves.
        roots = {ex.State((ex.parse('335'), ex.parse(h))): 1 for h in ('344', '346')}
        views = decisions(roots)
        uniform = ex.encode({v: [F(1, len(v.actions))] * len(v.actions) for v in views})
        result, _ = ex.audit(roots, uniform, 'net')
        self.assertEqual(result['lower'], brute_force(roots, views, 1))
        self.assertEqual(result['upper'], brute_force(roots, views, 0))
        self.assertEqual(result['upper'], 1)
        self.assertTrue(all(brute_force({s: 1}, views, 0) == 3 for s in roots))

    def test_reject_illegal_probability_and_detect_suboptimal_lead(self):
        bad = dict(self.profiles['33344567/net'])
        bad['0/333/3/'] = {'333': '2'}
        with self.assertRaises(ValueError):
            ex.audit(ex.deals(), bad, 'net')
        bad['0/333/3/'] = {'3': '1'}
        changed, _ = ex.audit(ex.deals(), bad, 'net')
        self.assertLess(changed['lower'], changed['upper'])


if __name__ == '__main__':
    unittest.main()
