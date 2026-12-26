"""Public-information inference and immediate response probabilities."""

from collections import Counter
import unittest

from pp45.belief import answer_rates, sample_hands
from pp45.engine import DECK, PASS, State, legal, parse, plays, remove


def move(text, kind="single"):
    hand = parse(text)
    return next(m for m in plays(hand) if m.kind == kind and m.cards == hand)


class BeliefTests(unittest.TestCase):
    def test_deal_sampling_is_repeatable_and_weights_physical_cards(self):
        hand = parse("334455667789TJQ")
        samples = sample_hands(hand, 15, (), 0, 2400)
        self.assertEqual(len(samples), 2400)
        self.assertEqual(samples[:50], sample_hands(hand, 15, (), 0, 50))
        pool = Counter(remove(DECK, hand))
        self.assertTrue(all(len(h) == 15 and Counter(h) <= pool for h in samples))
        # A and 2 are unique. The chance of both is (15/30)(14/29).
        both = sum(14 in h and 16 in h for h in samples)
        self.assertAlmostEqual(both / len(samples), 7 / 29, delta=0.03)

    def test_exact_one_card_distribution_from_public_history(self):
        # The same previous actions are legal with different hidden cards.
        histories = []
        for hidden in ("3", "A"):
            state = State((parse("TTTTQQQQ7777345"), parse("888999456KJJJJ" + hidden)), turn=1)
            for m in (move("888999456K", "plane"), move("TTTT", "bomb"),
                      move("JJJJ", "bomb"), move("QQQQ", "bomb"), PASS):
                state = state.play(m)
            histories.append(state.history)
        self.assertEqual(histories[0], histories[1])
        hand = parse("7777345")
        expected = Counter((r,) for r in parse("333445566689KKA2"))
        self.assertEqual(Counter(sample_hands(hand, 1, histories[0], 0, 2)), expected)
        actions = legal(hand, 1)
        n, rates = answer_rates(hand, 1, histories[0], 0, actions)
        self.assertEqual(n, 16)
        self.assertEqual(rates[move("7")], 6 / 16)
        self.assertEqual(rates[move("7777", "bomb")], 0)
        self.assertEqual(rates[move("7777345", "four")], 0)

    def test_pass_excludes_later_cards_that_would_have_formed_pair_or_bomb(self):
        # After passing 88, the rival later played a 9. Another 9 in hand
        # now would have let them respond then. Even a low bomb was illegal
        # to keep intact across that forced pass.
        history = ((1, move("88", "pair")), (0, PASS), (1, move("5")), (0, move("9")))
        samples = sample_hands(parse("6AK"), 8, history, 1)
        self.assertEqual(len(samples), 72)
        for cards in samples:
            self.assertNotIn(9, cards)
            before = tuple(sorted(cards + (9,)))
            self.assertEqual(legal(before, 4, history[0][1]), (PASS,))

    def test_pass_on_bomb_permits_smaller_bomb(self):
        history = ((0, move("8888", "bomb")), (1, PASS))
        cards = sample_hands(parse("KKKA2"), 15, history, 0, 150)
        self.assertTrue(any(any(h.count(r) == 4 for r in range(3, 8)) for h in cards))
        self.assertTrue(all(legal(h, 5, history[0][1]) == (PASS,) for h in cards))

    def test_pass_on_straight_rechecks_full_historical_hand(self):
        history = ((0, move("34567", "straight")), (1, PASS),
                   (0, move("3")), (1, move("8")))
        samples = sample_hands(parse("4K"), 8, history, 0)
        self.assertEqual(len(samples), 72)
        for cards in samples:
            self.assertEqual(legal(tuple(sorted(cards + (8,))), 3, history[0][1]), (PASS,))

    def test_report_single_and_missing_samples(self):
        history = ((1, move("7")),)
        samples = sample_hands(parse("3"), 1, history, 0)
        self.assertEqual(Counter(samples), Counter((r,) for r in parse("333444455556666777")))
        impossible = ((0, move("3")), (1, PASS))
        self.assertEqual(answer_rates(parse("77"), 5, impossible, 0, (move("7"),)), (0, {}))

    def test_finishing_move_ends_play_before_a_higher_reply(self):
        (play,) = legal(parse("3"), 15)
        n, rates = answer_rates(parse("3"), 15, (), 0, (play,))
        self.assertGreater(n, 0)
        self.assertEqual(rates[play], 0)


if __name__ == "__main__":
    unittest.main()
