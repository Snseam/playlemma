"""Public-history and scoring checks for the one-card endgame evaluator."""

from collections import Counter
import random
import unittest

from pp45.engine import DECK, PASS, State, deal, legal, parse, plays, show
from pp45.oracle import one_card_values


def prior(symbols):
    return tuple(parse(symbol) for symbol in symbols)


def referee_values(states):
    """Slow reference: advance all worlds using the referee's full transitions."""
    values = {}
    for action in states[0].actions():
        score, ongoing = 0, []
        for state in states:
            after = state.play(action)
            if after.winner is None:
                (forced,) = after.actions()
                after = after.play(forced)
            if after.winner is None:
                ongoing.append(after)
            else:
                score += after.scores[0]
        if ongoing:
            # On every live branch the opponent has returned the lead by passing.
            score += max(referee_values(ongoing).values()) * len(ongoing)
        values[action] = score / len(states)
    return values


class OneCardTests(unittest.TestCase):
    def test_winning_immediately_can_cost_points(self):
        sample = prior("355A")
        values = one_card_values(parse("7777345"), sample)
        by_type = {a.kind: v for a, v in values.items()}
        self.assertEqual(by_type["four"], 1)
        self.assertEqual(by_type["bomb"], (11 + 9 + 9 + 8) / 4)
        self.assertEqual(max(values, key=values.get).kind, "bomb")
        self.assertEqual(one_card_values(parse("7777345"), sample[::-1]), values)

    def test_last_single_weights_and_pass_updates(self):
        values = one_card_values(parse("34566"), prior("3568"))
        self.assertEqual({show(a.cards): v for a, v in values.items()}, {"6": -1.5, "66": -1})
        # The highest possible opposing card wins at once. No recursive branch remains.
        self.assertEqual(list(one_card_values(parse("345"), prior("2")).values()), [-2])

    def test_hidden_worlds_cannot_select_different_continuations(self):
        hand = parse("33445678")
        single = next(a for a in legal(hand, 1) if a.kind == "single")
        # Either card passes against the 8. A player who secretly knew the card
        # could achieve an average of 0. A single common continuation earns -0.5.
        visible = one_card_values(hand, prior("58"))[single]
        clairvoyant = [one_card_values(hand, prior(r))[single] for r in "58"]
        self.assertEqual(clairvoyant, [1, -1])
        self.assertEqual(visible, -0.5)

    def test_pending_bomb_and_cover(self):
        target = next(m for m in plays(parse("5555")) if m.kind == "bomb")
        self.assertEqual(one_card_values(parse("3467"), prior("9A"), target), {PASS: -14})
        self.assertEqual(one_card_values(parse("4444"), prior("36"), target), {PASS: -14})
        values = one_card_values(parse("6666"), prior("34"), target)
        self.assertEqual([(m.kind, v) for m, v in values.items()], [("bomb", 11)])
        self.assertEqual(max(one_card_values(parse("33334444"), prior("69")).values()), 21)

    def test_terminal_special_hands(self):
        for text, kind in (("333", "triple"), ("3334", "triple"), ("3344", "pairs"),
                           ("3334445", "plane"), ("34567", "straight"), ("888834", "four")):
            with self.subTest(hand=text):
                values = one_card_values(parse(text), prior("A2"))
                self.assertEqual([v for a, v in values.items() if a.kind == kind and
                                  len(a.cards) == len(text)], [1])

    def test_bad_information(self):
        for hand, sample in (("34", ()), ("34", (parse("56"),)), ("A4", prior("A")),
                             ("4444", prior("4")), ("3456789TJ", prior("2"))):
            with self.subTest(hand=hand, sample=sample), self.assertRaises(ValueError):
                one_card_values(parse(hand), sample)

    def test_reachable_deals_match_referee_tree(self):
        rng = random.Random(99128)
        checked = 0
        for seed in range(80):
            state = deal(seed)
            while state.winner is None:
                player = state.turn
                own, other = state.hands[player], state.hands[1 - player]
                if 2 <= len(own) <= 6 and len(other) == 1:
                    seen = Counter(own)
                    for _, move in state.history:
                        seen.update(move.cards)
                    candidates = list((Counter(DECK) - seen).elements())
                    sample = (other,) + tuple((r,) for r in rng.sample(candidates, 3))
                    worlds = [State((own, h), target=state.target) for h in sample]
                    self.assertEqual(one_card_values(own, sample, state.target), referee_values(worlds))
                    checked += 1
                    break
                state = state.play(rng.choice(state.actions()))
        self.assertGreater(checked, 10)


if __name__ == "__main__":
    unittest.main()
