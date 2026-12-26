"""PP 双人 15 张的规则回归。残局以剩余手牌开始，得分从该时刻起算。"""

from collections import Counter
import random
import unittest

from pp45.engine import DECK, PASS, State, deal, legal, parse, plays, remove, show


def lead(text, kind):
    """Find a complete lead of the indicated type without assuming action order."""
    hand = parse(text)
    (move,) = (m for m in plays(hand) if m.cards == hand and m.kind == kind)
    return move


def step(state, text, kind):
    actions = state.actions()
    move = PASS if kind == "pass" else lead(text, kind)
    if move not in actions:
        raise AssertionError(f"{move} not in {actions}")
    return state.play(move)


class DeckTests(unittest.TestCase):
    def test_rank_counts_and_order(self):
        expected = Counter({**{r: 4 for r in range(3, 13)}, 13: 3, 14: 1, 16: 1})
        self.assertEqual(Counter(DECK), expected)
        self.assertEqual(len(DECK), 45)
        self.assertEqual(parse("2AKQJT9876543"), (*range(3, 15), 16))
        self.assertEqual(show(parse("2AKQJT9876543")), "3456789TJQKA2")
        self.assertEqual(remove(parse("3344A"), parse("34")), parse("34A"))
        with self.assertRaises(ValueError):
            remove(parse("3344A"), parse("333"))

    def test_deals_are_repeatable_and_conserve_cards(self):
        first = set()
        for seed in range(64):
            state = deal(seed)
            self.assertEqual(state, deal(seed))
            first.add(state.turn)
            a, b = state.hands
            self.assertEqual((len(a), len(b)), (15, 15))
            self.assertLessEqual(Counter(a + b), Counter(DECK))
            self.assertEqual(sum((Counter(DECK) - Counter(a + b)).values()), 15)
        self.assertEqual(first, {0, 1})


class LegalPlayTests(unittest.TestCase):
    def test_forced_response_including_only_bomb_and_splitting(self):
        target = lead("KK", "pair")
        hand = parse("333346")
        self.assertEqual(legal(hand, 3, target), (lead("3333", "bomb"),))
        self.assertEqual(legal(parse("3377A2"), 3, target), (PASS,))
        options = legal(hand, 3, lead("44", "pair"))
        self.assertEqual(options, (lead("3333", "bomb"),))
        choices = legal(parse("7777A"), 2, lead("66", "pair"))
        self.assertEqual(set(choices), {lead("77", "pair"), lead("7777", "bomb")})
        state = State((parse("7777A"), parse("34")), target=lead("66", "pair"))
        with self.assertRaises(ValueError):
            state.play(PASS)
        with self.assertRaises(ValueError):
            state.play(lead("A", "single"))

    def test_reporting_one_only_restricts_single_cards(self):
        hand = parse("44555K2")
        moves = legal(hand, 1)
        self.assertEqual([show(m.cards) for m in moves if m.kind == "single"], ["2"])
        self.assertIn(lead("44", "pair"), moves)
        self.assertIn(lead("44555", "triple"), moves)
        self.assertEqual(legal(hand, 1, lead("6", "single")), (lead("2", "single"),))
        self.assertEqual(legal(parse("55KK"), 1, lead("A", "single")), (PASS,))
        self.assertEqual(legal(parse("55KK"), 1, lead("T", "single")), (lead("K", "single"),))

    def test_run_length_and_high_card(self):
        self.assertEqual(lead("TJQKA", "straight").rank, 14)
        self.assertEqual(lead("JJQQKK", "pairs").rank, 13)
        self.assertEqual(lead("3344", "pairs").rank, 4)
        for text, kind in (("3456", "straight"), ("JQKA2", "straight"), ("3344557", "pairs")):
            self.assertFalse(any(m.kind == kind and m.cards == parse(text) for m in plays(parse(text))))
        higher = legal(parse("456789"), 6, lead("34567", "straight"))
        self.assertEqual({show(m.cards) for m in higher}, {"45678", "56789"})
        self.assertEqual(legal(parse("778899"), 5, lead("334455", "pairs")),
                         (lead("778899", "pairs"),))
        self.assertEqual(legal(parse("334455"), 5, lead("7788", "pairs")), (PASS,))

    def test_triples_wings_and_last_turn(self):
        for text in ("77789", "77788"):
            self.assertEqual(lead(text, "triple").rank, 7)
        for text in ("333", "3334"):
            self.assertEqual(lead(text, "triple").rank, 3)
            self.assertNotIn(lead(text, "triple"), plays(parse("33345")))
        self.assertNotIn("bomb", {m.kind for m in plays(parse("333"))})
        self.assertEqual(legal(parse("7778"), 3, lead("55534", "triple")), (PASS,))
        self.assertEqual(legal(parse("77789"), 3, lead("555AK", "triple")),
                         (lead("77789", "triple"),))

    def test_planes_short_only_when_going_out(self):
        for wings in ("", "5", "56", "567", "5678"):
            cards = "333444" + wings
            plane = lead(cards, "plane")
            self.assertEqual(plane.rank, 4)
            self.assertEqual(plane in plays(parse(cards + "9")), len(wings) == 4)
        target = lead("3334445588", "plane")
        self.assertEqual(legal(parse("6667779TJQ"), 3, target),
                         (lead("6667779TJQ", "plane"),))
        self.assertEqual(legal(parse("6667779TJ"), 3, target), (PASS,))

    def test_four_with_two_only_at_finish_and_four_with_three_is_ordinary(self):
        short = lead("777734", "four")
        self.assertNotIn(short, plays(parse("7777345")))
        self.assertIn(lead("7777345", "four"), plays(parse("7777345K")))
        self.assertNotIn(short, legal(parse("777734"), 3, lead("666689T", "four")))
        end = step(State((parse("7777345"), parse("89T"))), "7777345", "four")
        self.assertEqual((end.winner, end.bombs, end.scores), (0, (0, 0), (3, -3)))


class SettlementTests(unittest.TestCase):
    def test_one_card_and_full_shutout(self):
        for loser, points in (("4", 1), ("345", 3), ("33445566778899", 14), ("33445566778899T", 30)):
            state = State((parse(loser), parse("2")), turn=1)
            self.assertEqual(step(state, "2", "single").scores, (-points, points))

    def test_bomb_over_bomb_only_last_counts(self):
        state = State((parse("33335"), parse("44446")))
        state = step(state, "3333", "bomb")
        self.assertEqual(state.bombs, (0, 0))
        self.assertEqual(state.actions(), (lead("4444", "bomb"),))
        state = step(state, "4444", "bomb")
        self.assertEqual(state.bombs, (0, 0))
        state = step(state, "", "pass")
        self.assertEqual(state.bombs, (0, 1))
        self.assertEqual(state.turn, 1)
        self.assertIsNone(state.target)
        self.assertEqual(step(state, "6", "single").scores, (-11, 11))

    def test_counter_bomb_as_last_play_scores_immediately(self):
        state = State((parse("33335"), parse("4444")))
        end = step(step(state, "3333", "bomb"), "4444", "bomb")
        self.assertEqual((end.winner, end.bombs, end.scores), (1, (0, 1), (-11, 11)))

    def test_bombs_in_separate_tricks_cancel(self):
        state = State((parse("777734"), parse("66665")))
        for text, kind in (("7777", "bomb"), ("", "pass"), ("3", "single"),
                           ("6666", "bomb"), ("", "pass"), ("5", "single")):
            state = step(state, text, kind)
        self.assertEqual((state.winner, state.bombs, state.scores), (1, (1, 1), (-1, 1)))

    def test_bomb_is_better_than_going_out_against_a_single(self):
        # Our hand already contains all four 7s.
        for last in "345689TJQKA2":
            with self.subTest(last=last):
                state = State((parse("7777345"), parse(last)))
                direct = step(state, "7777345", "four")
                self.assertEqual((direct.winner, direct.scores), (0, (1, -1)))
                state = step(state, "7777", "bomb")
                while state.winner is None:
                    (forced,) = state.actions()
                    state = state.play(forced)
                expected = 11 if last in "34" else 9 if last == "5" else 8
                self.assertEqual(state.winner, 0 if last in "34" else 1)
                self.assertEqual(state.scores, (expected, -expected))

    def test_seven_card_decision_reachable_from_real_size_hands(self):
        # Same public history with three different unseen last cards. The
        # earlier queen bomb is a common +10, not part of the decision gain.
        for last, score in (("3", 21), ("5", 19), ("A", 18)):
            state = State((parse("TTTTQQQQ7777345"), parse("888999456KJJJJ" + last)), turn=1)
            self.assertLessEqual(Counter(sum(state.hands, ())), Counter(DECK))
            for text, kind in (("888999456K", "plane"), ("TTTT", "bomb"),
                               ("JJJJ", "bomb"), ("QQQQ", "bomb"), ("", "pass")):
                state = step(state, text, kind)
            self.assertEqual(state.hands, (parse("7777345"), parse(last)))
            self.assertEqual(state.bombs, (1, 0))
            self.assertEqual(step(state, "7777345", "four").scores, (11, -11))
            state = step(state, "7777", "bomb")
            while state.winner is None:
                (forced,) = state.actions()
                state = state.play(forced)
            self.assertEqual(state.scores, (score, -score))

    def test_random_games_terminate_conserve_cards_and_pay_zero_sum(self):
        rng = random.Random(65421)
        for seed in range(100):
            state = deal(seed)
            starting = state.hands
            used = [Counter(), Counter()]
            for _ in range(60):  # At most 29 card moves, each followed by at most one pass.
                if state.winner is not None:
                    break
                options = state.actions()
                self.assertTrue(options)
                self.assertEqual(len(set(options)), len(options))
                if PASS in options:
                    self.assertIsNotNone(state.target)
                    self.assertEqual(options, (PASS,))
                player = state.turn
                action = rng.choice(options)
                used[player].update(action.cards)
                state = state.play(action)
                self.assertEqual(state.history[-1], (player, action))
                for seat in (0, 1):
                    self.assertEqual(used[seat] + Counter(state.hands[seat]), Counter(starting[seat]))
            self.assertIsNotNone(state.winner, f"seed {seed} did not finish")
            self.assertFalse(state.hands[state.winner])
            left = len(state.hands[1 - state.winner])
            base = 30 if left == 15 else left
            expected = (1 if state.winner == 0 else -1) * base + 10 * (state.bombs[0] - state.bombs[1])
            self.assertEqual(state.scores, (expected, -expected))


if __name__ == "__main__":
    unittest.main()
