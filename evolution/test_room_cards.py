"""Synthetic fixtures only. No model files, private deals or live endpoints."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pp45 import engine
from pp45.engine import Move, PASS, State, parse, show
from pp45.player import View

from evolution import arena, bot, room_cards as cards, room_rules as rules, rooms, store
from evolution.room_cards import ACES, PP45, PP48, State48, legal48
from evolution.room_policy import choose48


def hand(text):
    return tuple(sorted(parse(c)[0] for c in text))


class CardTests(unittest.TestCase):
    def test_physical_ids_and_legacy_deal_parity(self):
        self.assertEqual(PP45.codes, (*range(9, 52), 3, 8))
        self.assertEqual(set(PP48.codes) - set(PP45.codes), {1, 2, 52})
        self.assertEqual(cards.decode(PP48, [1, 2, 3, 8, 49, 50, 51, 52]), hand("KKKKAAA2"))
        self.assertEqual(cards.decode(PP45, PP45.codes), engine.DECK)
        self.assertEqual(Counter(map(cards.rank, PP48.codes)), Counter({
            **{i: 4 for i in range(3, 14)}, 14: 3, 16: 1}))
        for deck, codes in [(PP45,[1]), (PP45,[52]), (PP48,[1,1]), (PP48,[True]), (PP48,[4]),
                            (PP48,[8.0]), (PP48,[53])]:
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                cards.decode(deck, codes)
        for seed in range(100):
            self.assertEqual(cards.deal(PP45, seed, 1).hands, engine.deal(seed).hands)
            a, b = cards.draw(PP48, seed)
            self.assertEqual((len(a), len(b), len(set(a + b))), (16, 16, 32))
            self.assertEqual(len(set(PP48.codes) - set(a+b)), 16)

    def test_aces_beat_every_bomb_no_duplicate_interpretation(self):
        for r in range(3, 14):
            bomb = Move("bomb", (r,)*4, r)
            self.assertEqual(legal48(hand("AAA2"), 1, bomb), (ACES,))
            self.assertEqual(legal48(bomb.cards, 2, ACES), (PASS,))
        self.assertEqual(legal48(hand("AAA"), 3, Move("single", (16,), 16)), (ACES,))
        leads = legal48(hand("AAA"), 2)
        self.assertEqual([m.kind for m in leads], ["single", "pair", "bomb"])
        self.assertIn(Move("triple", hand("34AAA"), 14), legal48(hand("34AAA"), 2))
        self.assertIn(Move("plane", hand("KKKAAA"), 14), legal48(hand("KKKAAA"), 2))
        self.assertEqual([m.rank for m in legal48(hand("3AAA2"), 1) if m.kind == "single"], [16])

    def test_covered_bomb_and_going_out(self):
        kings = Move("bomb", hand("KKKK"), 13)
        state = State48((hand("3KKKK"), hand("4AAA"))).play(kings).play(ACES)
        self.assertIsInstance(state, State48)
        self.assertEqual(state.actions(), (PASS,))
        after = state.play(PASS)
        self.assertEqual(after.bombs, (0, 1))
        self.assertEqual(after.play(after.actions()[0]).scores, (-11, 11))
        end = State48((hand("3KKKK"), hand("AAA"))).play(kings).play(ACES)
        self.assertEqual((end.winner, end.bombs, end.scores), (1, (0, 1), (-11, 11)))
        for move in legal48(hand("34AAA"), 2):
            if move.kind == "triple":
                end = State48((hand("34AAA"), hand("56"))).play(move)
                self.assertEqual(end.scores, (2, -2))

    def test_four_with_two_and_shutout_boundaries(self):
        six = hand("333345")
        last = Move("four", six, 3)
        self.assertIn(last, engine.legal(six, 2))
        self.assertNotIn(last, legal48(six, 2))
        with self.assertRaises(ValueError):
            State48((six, hand("67"))).play(last)
        self.assertIn(Move("four", hand("345KKKK"), 13), legal48(hand("345KKKK"), 2))
        self.assertIn(Move("bomb", hand("KKKK"), 13), legal48(hand("34KKKK"), 2))
        left = hand("3333444455556666")
        self.assertEqual(State48(((), left)).scores, (32, -32))
        self.assertEqual(State48((left, ()), bombs=(1, 0)).scores, (-22, 22))
        self.assertEqual(State48(((), left[:-1])).scores, (15, -15))
        self.assertEqual(State(((), left[:-1])).scores, (30, -30))

    def test_projection_and_public_policy(self):
        codes = (9, 10, 11, 12, 13, 1, 2, 3)
        start = State48((cards.decode(PP48, codes), hand("456")))
        state = start.play(Move("single", (3,), 3))
        f = arena.frame(state, 0, codes)
        self.assertEqual(f["view"]["hand_codes"], [10,11,12,13,1,2,3])
        self.assertFalse(f["actions"])
        for seed in range(20):
            state = cards.deal(PP48, seed, seed % 2)
            initial = cards.draw(PP48, seed)
            while state.winner is None:
                player = state.turn
                f = arena.frame(state, player, initial[player])
                own = f["view"]["hand_codes"]
                self.assertEqual(cards.decode(PP48, own), state.hands[player])
                for a in f["actions"]:
                    self.assertTrue(set(a["card_codes"]) <= set(own))
                    self.assertEqual(show(cards.decode(PP48, a["card_codes"])), a["cards"])
                i = choose48(View.from_state(state))
                state = state.play(state.actions()[i])
            self.assertEqual(sum(state.scores), 0)

    def test_ledger_uses_the_actual_deck(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        seeds = store.reserve(home, "fixture", 2, [101, 102], signature_for=rooms.signature48)
        store.assert_allocation(home, "fixture", seeds, signature_for=rooms.signature48)
        with self.assertRaisesRegex(ValueError, "ledger"):
            store.assert_allocation(home, "fixture", seeds)

    def test_template_identity_and_strict_pairings(self):
        spec = bot.room_spec("local", 8, "slow", cards=16)
        self.assertEqual(rules.normalize(spec, "local"), spec)
        for change in [dict(template=PP45.template), dict(game=PP45.game), dict(dealer=PP45.dealer),
                       dict(changes=PP45.scoring), dict(aaa_bomb=False), dict(template=[])]:
            with self.subTest(change=change), self.assertRaises(arena.Problem) as err:
                rules.normalize(spec | change, "local")
            self.assertEqual(err.exception.code, 422)
        with patch.object(rules, "engine_id", return_value="fixture"):
            standard = rules.binding(bot.room_spec("local", 8, "slow"))
        with patch.object(rules, "engine_id", side_effect=AssertionError("15-card weights")):
            other = rules.binding(spec)
            longer = rules.binding(bot.room_spec("local", 10, "slow", cards=16))
        for key in ("rules_id", "dealer_id", "policy_id", "track_id", "binding_id"):
            self.assertNotEqual(standard[key], other[key])
        self.assertEqual(longer["policy_id"], other["policy_id"])
        self.assertNotEqual(longer["track_id"], other["track_id"])


if __name__ == "__main__":
    unittest.main()
