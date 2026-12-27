"""Regression tests for the isolated DDZ54 referee, policies and public API."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from random import Random
import unittest

from adapters import doudizhu as api
from engines.doudizhu import bid_model
from engines.doudizhu.player import choose, min_leads
from projects.doudizhu.rules import (
    BIDS, DECK, PASS, ROCKET, State, beats, cards, deal, legal, parse, plays, settle,
)


def move(text):
    hand = parse(text)
    (result,) = [m for m in plays(hand) if m.cards == hand]
    return result


def fixture(a, b, c, bid=2):
    return State(tuple(map(parse, (a, b, c))), (), 0, bid=bid, bidder=0, landlord=0)


def play_cards(state, text):
    return state.step(state.actions().index(move(text) if text else PASS))


def classify(hand):
    """Recognize one complete subset by its multiplicity histogram, independently of runs()."""
    if hand == (13, 14):
        return "rocket"
    hist = Counter(hand)
    freq = sorted(hist.values())
    if len(freq) == 1:
        return {1: "single", 2: "pair", 3: "triple", 4: "bomb"}[freq[0]]
    if 4 in freq:
        return {(1, 1, 4): "four_two", (2, 4): "four_two",
                (2, 2, 4): "four_pairs"}.get(tuple(freq))
    k = freq[-1]
    core = [r for r, n in hist.items() if n == k]
    n = len(core)
    if n > 1 and (max(core) > 11 or max(core) - min(core) + 1 != n):
        return None
    if k == 1:
        return "straight" if n >= 5 else None
    if k == 2:
        return "pairs" if n >= 3 and len(hist) == n else None
    family = "plane" if n >= 2 else "triple"
    if not freq[:-n]:
        return family
    if sum(freq[:-n]) == n:
        return family + "_one"
    if freq[:-n] == [2] * n:
        return family + "_pair"
    return None


class Combinations(unittest.TestCase):
    def test_representative_hands_against_subset_oracle(self):
        for text in ("3334445566XY", "333344445566", "89TJQKA22XY",
                     "333444555678", "334455667788", "JJJQQQKKKAAA", "KKKAAA222XY"):
            hand = parse(text)
            actual = plays(hand)
            expected = {}
            for length in range(1, len(hand) + 1):
                for subset in set(combinations(hand, length)):
                    if kind := classify(subset):
                        expected[subset] = kind
            self.assertEqual(len(actual), len(expected), text)
            self.assertEqual({m.cards: m.kind for m in actual}, expected, text)

    def test_wings_and_comparison(self):
        for text, kind in (("33344455", "plane_one"), ("3334445566", "plane_pair"),
                           ("333444555678", "plane_one"), ("444455", "four_two"),
                           ("44445566", "four_pairs"), ("3333XY", "four_two"),
                           ("333444555666778899TT", "plane_pair"), ("QQQKKKAAA", "plane"),
                           ("333444555666777888", "plane")):
            self.assertEqual(move(text).kind, kind)
        for text in ("JQKA2", "KKAA22", "AAA222", "3344", "33334445", "3334445555",
                     "33334444", "333444556", "KKKK2222"):
            self.assertNotIn(parse(text), [m.cards for m in plays(parse(text))])
        self.assertTrue(beats(move("44455533"), move("333444XY")))
        self.assertFalse(beats(move("444555"), move("333444XY")))
        self.assertFalse(beats(move("444555666"), move("333444")))
        self.assertTrue(beats(move("3333"), move("2222XY")))
        self.assertTrue(beats(move("2222"), move("3333")))
        self.assertTrue(beats(ROCKET, move("2222")))
        self.assertFalse(beats(ROCKET, ROCKET))
        self.assertEqual(legal(parse("2222XY"), ROCKET), (PASS,))

    def test_family_filter_matches_all_plays(self):
        for seed in range(16):
            hand = deal(seed).step(3).actor().hand
            for target in plays(parse("333344455566677788XY")):
                expected = (PASS, *(m for m in plays(hand) if beats(m, target)))
                self.assertEqual(legal(hand, target), expected)


class Referee(unittest.TestCase):
    def test_bids_and_bottom(self):
        start = deal(880)
        leader = start.turn
        self.assertEqual(start.actions(), BIDS)
        self.assertEqual(start.public_cards, ())
        first = start.step(1)
        self.assertEqual(first.actions(), (BIDS[0], BIDS[2], BIDS[3]))
        second = first.step(1)
        self.assertEqual(second.actions(), (BIDS[0], BIDS[3]))
        s = second.step(0)
        self.assertEqual(s.turn, (leader + 1) % 3)
        self.assertEqual(s.turn, s.landlord)
        self.assertEqual(s.bid, 2)
        self.assertEqual(s.actor().bottom, start.bottom)
        self.assertEqual(len(s.actor().hand), 20)
        self.assertCountEqual(sum(s.hands, ()), DECK)
        for seat in range(3):
            self.assertEqual(api.view(s, seat)["public_cards"], cards(s.bottom))
        self.assertEqual(start.step(3).landlord, leader)
        self.assertEqual(len(start.step(3).history), 1)
        self.assertEqual(len(start.history), 0)

    def test_all_decline(self):
        s = deal(3).step(0).step(0).step(0)
        self.assertIsNone(api.turn(s))
        self.assertEqual(api.actions(s), [])
        self.assertEqual(api.view(s, 2)["public_cards"], [])
        self.assertEqual(api.result(s)["scores"], [0, 0, 0])
        with self.assertRaises(ValueError):
            s.step(0)

    def test_pass_and_reentry(self):
        s = fixture("39K", "58", "4J")
        self.assertNotIn(PASS, s.actions())
        s = play_cards(s, "3")
        self.assertIn(move("5"), s.actions())
        s = play_cards(s, "")
        s = play_cards(s, "4")
        s = play_cards(s, "")
        self.assertIn(move("5"), s.actions())  # Passing did not forfeit later opportunities.
        s = play_cards(s, "")
        self.assertEqual(s.turn, 2)
        self.assertIsNone(s.target)
        self.assertNotIn(PASS, s.actions())

    def test_spring_counter_spring_and_final_bomb(self):
        s = fixture("3333XY", "8", "9")
        for text in ("XY", "", "", "3333"):
            s = play_cards(s, text)
        self.assertEqual(settle(s)["scores"], [32, -16, -16])
        self.assertIn("春天", settle(s)["summary"])
        s = fixture("39", "4444", "X", 3)
        for text in ("3", "4444"):
            s = play_cards(s, text)
        self.assertEqual(settle(s)["scores"], [-24, 12, 12])
        self.assertIn("反春天", settle(s)["summary"])
        s = fixture("3333J", "44445", "XY", 1)
        for text in ("3333", "4444", "XY"):
            s = play_cards(s, text)
        self.assertEqual(settle(s)["scores"], [-32, 16, 16])

    def test_ordinary_farmer_and_four_with_wings(self):
        s = fixture("358", "46", "9")
        for text in ("3", "4", "", "5", "6"):
            s = play_cards(s, text)
        self.assertEqual(settle(s)["scores"], [-4, 2, 2])
        self.assertEqual(settle(play_cards(fixture("3333XY", "5", "6"), "3333XY"))["scores"],
                         [8, -4, -4])

    def test_indices_and_unfinished_result(self):
        s = deal(2)
        for bad in (-1, 4, False, 1.0, None):
            with self.assertRaises(ValueError):
                api.play(s, bad)
        for call, args in ((api.view, (s, -1)), (api.result, (s,)), (api.choose, (s, "bad")),
                           (api.analyze, (s, "win", -1)), (api.analyze, (s, "bad"))):
            with self.assertRaises(ValueError):
                call(*args)


class PublicPolicy(unittest.TestCase):
    def test_hidden_invariance(self):
        s = deal(55)
        for stage in ("bid", "play"):
            if stage == "play":
                s = s.step(3)
            actor = s.turn
            a, b = (actor + 1) % 3, (actor + 2) % 3
            h = list(s.hands)
            h[a], h[b] = h[b], h[a]
            bottom = s.bottom
            if stage == "bid":
                h[a], bottom = tuple(sorted(h[a][3:] + bottom)), h[a][:3]
                self.assertNotEqual(bottom, s.bottom)
            alt = replace(s, hands=tuple(h), bottom=bottom)
            self.assertEqual(s.actor(), alt.actor())
            self.assertEqual(api.view(s, actor), api.view(alt, actor))
            for profile in api.info()["profiles"]:
                self.assertEqual(api.choose(s, profile), api.choose(alt, profile))
            for goal in api.info()["objectives"]:
                self.assertEqual(api.analyze(s, goal), api.analyze(alt, goal))

    def test_objectives_and_cooperation(self):
        s = fixture("3333XY", "44445", "6789T")
        self.assertEqual(s.actions()[api.analyze(s, "win")["choice"]].kind, "four_two")
        self.assertEqual(s.actions()[api.analyze(s, "net")["choice"]], ROCKET)
        s = fixture("49", "38", "5JK")
        s = replace(s, turn=1)
        s = play_cards(s, "8")
        self.assertEqual(s.actions()[choose(s.actor(), "v2")], PASS)
        self.assertEqual(min_leads(parse("33445567")), 3)

    def test_public_contract_and_conservation(self):
        rng = Random(2026)
        self.assertEqual(api.info()["profiles"], ["standard", "fast"])
        json.dumps(api.info(), allow_nan=False)
        for seed in range(21):
            s = api.new_game(seed)
            self.assertEqual(s, api.new_game(seed))
            while api.turn(s) is not None:
                seat = api.turn(s)
                legal_actions = api.actions(s)
                v = api.view(s, seat)
                self.assertEqual(v["hand"], cards(s.hands[seat]))
                self.assertEqual(v["counts"], list(map(len, s.hands)))
                self.assertNotIn("seed", v)
                profile = api.info()["profiles"][seed % 2]
                index = api.choose(s, profile) if seed % 3 else rng.randrange(len(legal_actions))
                if seed < 4:
                    for goal in api.info()["objectives"]:
                        report = api.analyze(s, goal, include=index)
                        self.assertIn(report["choice"], report["best_indices"])
                        self.assertEqual({r["index"] for r in report["actions"]}, set(range(len(legal_actions))))
                        if report["exact"]:
                            self.assertLessEqual(sum(v["counts"]), 8)
                            self.assertEqual(report["proof"]["lower"], report["proof"]["upper"])
                        if goal == "win":
                            self.assertEqual(api.choose(s, "standard"), report["choice"])
                        json.dumps([v, legal_actions, report], allow_nan=False)
                previous = s
                s = api.play(s, index)
                self.assertEqual(len(previous.history) + 1, len(s.history))
                self.assertLessEqual(len(s.history), 165)
                played = sum((m.cards for _, m in s.history), ())
                self.assertCountEqual(sum(s.hands, ()) + played +
                                      (s.bottom if s.landlord is None else ()), DECK)
            self.assertEqual(api.actions(s), [])
            self.assertEqual(sum(api.result(s)["scores"]), 0)
            json.dumps(api.result(s), allow_nan=False)

    def test_training_uses_own_opening_hand_and_keeps_v2_play(self):
        weak, strong = parse("33445566778899TJJ"), parse("333444556KAAA22XY")
        samples = [(bid_model.features(weak), 0), (bid_model.features(strong), 1)]
        fitted = bid_model.fit(samples, samples)
        self.assertGreater(bid_model.predict(fitted, strong), bid_model.predict(fitted, weak))
        for seed in range(8):
            s = deal(seed)
            for pending in (s, s.step(1), s.step(2)):
                actor = pending.actor()
                action = bid_model.choose(actor, fitted)
                self.assertTrue(0 <= action < len(actor.actions))
                other = replace(pending, bottom=())
                self.assertEqual(action, bid_model.choose(other.actor(), fitted))
            v = s.step(3).actor()
            self.assertEqual(bid_model.choose(v, fitted), choose(v, "v2"))

    def test_lesson_bank(self):
        questions = api.lessons()
        self.assertGreaterEqual(len(questions), 18)
        self.assertEqual(len(questions), len({q["id"] for q in questions}))
        for q in questions:
            self.assertEqual(set(q), {"id", "title", "question", "hand", "options"})
            grades = [api.grade(q["id"], i) for i in range(len(q["options"]))]
            self.assertTrue(any(x["correct"] for x in grades))
            self.assertFalse(all(x["correct"] for x in grades))
            for i, item in enumerate(grades):
                self.assertEqual(item["correct"], i in item["best_indices"])
                self.assertTrue(item["explanation"])
                if item["regret"] is not None:
                    self.assertEqual(item["correct"], item["regret"] == 0)
                json.dumps([q, item], allow_nan=False)
        with self.assertRaises(ValueError):
            api.grade("unknown", 0)
        with self.assertRaises(ValueError):
            api.grade(questions[0]["id"], -1)


if __name__ == "__main__":
    unittest.main()
