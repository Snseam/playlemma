from collections import Counter, defaultdict
from random import Random
import unittest

from pp45.engine import DECK, PASS, State, deal, parse, plays
from pp45.oracle import one_card_values
from pp45.player import View
from phase2.late import default_policy, enumerate_worlds, solve


def reference(states, policy):
    """Independent slow tree using the referee, grouping only public actions."""
    if states[0][0].winner is not None:
        return sum(s.scores[0] * w for s, w in states)
    if states[0][0].turn == 0:
        return max(reference([(s.play(a), w) for s, w in states], policy)
                   for a in states[0][0].actions())
    groups = defaultdict(list)
    for s, w in states:
        for a, p in policy(s.hands[1], len(s.hands[0]), s.target).items():
            groups[a].append((s.play(a), w*p))
    return sum(reference(group, policy) for group in groups.values())


class LateTests(unittest.TestCase):
    def test_agrees_with_one_card_information_set_oracle(self):
        for text, ranks in (("33445678", "58"), ("7777345", "355A"), ("34566", "3568")):
            s = State((parse(text), parse(ranks[0])))
            weights = Counter(parse(c) for c in ranks)
            values = solve(View.from_state(s), worlds=tuple(weights.items()))
            self.assertEqual(values, one_card_values(parse(text), tuple(parse(c) for c in ranks)))

    def test_exact_enumeration_has_physical_multiplicities(self):
        s = State((parse("345"), parse("66")))
        worlds = dict(enumerate_worlds(View.from_state(s)))
        self.assertEqual(worlds[parse("66")], 6)
        self.assertEqual(worlds[parse("67")], 16)
        self.assertEqual(worlds[parse("A2")], 1)
        self.assertEqual(sum(worlds.values()), 42*41//2)

    def test_worlds_obey_forced_pass_and_max_single(self):
        s = State((parse("45"), parse("366")))
        s = s.play(next(a for a in s.actions() if a.cards == parse("5")))
        s = s.play(next(a for a in s.actions() if a.cards == parse("6")))
        s = s.play(PASS)
        view = View.from_state(s)
        # The opposing player is now the original first player, whose known
        # remaining card is hidden from the solver. All original own plays
        # are checked on reconstructed hands and cannot use an illegal 5.
        worlds = enumerate_worlds(view)
        self.assertTrue(worlds)
        self.assertTrue(all(h[0] <= 6 for h, _ in worlds))

    def test_referee_tree_with_stochastic_opponent(self):
        def uniform(hand, count, target):
            moves = State((hand, (3,)*count), target=target).actions()
            return {m: 1/len(moves) for m in moves}

        for ours, theirs in (("3466", ("55", "78", "A2")),
                             ("44445", ("66", "38", "99")),
                             ("33789", ("456", "QQQ", "TT2"))):
            hand = parse(ours)
            worlds = tuple((parse(h), float(i+1)) for i, h in enumerate(theirs))
            v = View.from_state(State((hand, worlds[0][0])))
            values = solve(v, worlds=worlds, opponent_policy=uniform)
            for action, score in values.items():
                states = [(State((hand, other)).play(action), w) for other, w in worlds]
                expected = reference(states, uniform)/sum(w for _, w in worlds)
                self.assertAlmostEqual(score, expected, places=10)

    def test_bomb_payment_and_covered_bomb(self):
        target = next(m for m in plays(parse("5555")) if m.kind == "bomb")
        cases = (("6666", "78", 12), ("34", "78", -12))
        for us, them, expected in cases:
            s = State((parse(us), parse(them)), target=target)
            values = solve(View.from_state(s), worlds=((parse(them),1),))
            self.assertEqual(list(values.values()), [expected])

    def test_blind_to_actual_other_hand(self):
        a = View.from_state(State((parse("34566"),parse("77"))))
        b = View.from_state(State((parse("34566"),parse("A2"))))
        self.assertEqual(a, b)
        self.assertEqual(solve(a), solve(b))

    def test_budget_failure_and_invalid_distribution(self):
        v = View.from_state(State((parse("34566"),parse("77"))))
        self.assertEqual(solve(v, max_nodes=1), {})
        self.assertEqual(solve(v, max_worlds=1), {})
        for weight in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                solve(v, worlds=((parse("77"), weight),))
        with self.assertRaises(ValueError):
            solve(v, opponent_policy=lambda h, n, t: {PASS:1})

    def test_reachable_histories_and_reference_tree(self):
        rng = Random(99301)
        tested = 0
        for seed in range(90):
            s = deal(seed)
            while s.winner is None:
                own, other = s.hands[s.turn], s.hands[1-s.turn]
                if 2 <= len(own) <= 4 and len(other) in (2,3):
                    v = View.from_state(s)
                    worlds = enumerate_worlds(v)
                    self.assertTrue(worlds)
                    self.assertIn(other, dict(worlds))
                    # A few worlds suffice to test the independent full
                    # transition tree without making this unit test costly.
                    sample = worlds[:3]
                    values = solve(v, worlds=sample)
                    self.assertTrue(values)
                    mass = sum(w for _,w in sample)
                    for a, score in values.items():
                        states = [(State((own,h),target=s.target).play(a),w) for h,w in sample]
                        self.assertAlmostEqual(score,reference(states,default_policy)/mass,places=10)
                    tested += 1
                    break
                s = s.play(rng.choice(s.actions()))
            if tested >= 15:
                break
        self.assertGreaterEqual(tested,15)


if __name__ == "__main__":
    unittest.main()
