import json
import unittest
from collections import Counter
from dataclasses import fields, replace
from itertools import combinations, combinations_with_replacement
from random import Random
from unittest.mock import patch

from adapters import guandan as api
from engines.guandan import policy
from engines.guandan.search import LeadSearch
from projects.guandan.cards import BIG, DECK, PASS, SMALL, Move, beats, legal, parse, wild
from projects.guandan.game import Observation, State, _tribute, deal, next_deal


def _brute(hand, level):
    """Independent small-hand oracle. Assign wildcard ranks to EVERY subset."""
    found = set()
    heart = 4 * level + 1
    for n in range(1, len(hand) + 1):
        for cards in set(combinations(hand, n)):
            if n == 1:
                found.add(Move("single", cards, cards[0] // 4))
                continue
            if cards == (SMALL, SMALL, BIG, BIG):
                found.add(Move("kings", cards))
            base = [c // 4 for c in cards if c != heart]
            for extra in combinations_with_replacement(range(2, 15), n - len(base)):
                count = Counter(base + list(extra))
                sizes = sorted(count.values())
                if len(count) == 1:
                    kind = {2: "pair", 3: "triple"}.get(n, "bomb")
                    found.add(Move(kind, cards, next(iter(count))))
                if sizes == [2, 3]:
                    found.add(Move("house", cards, max(count, key=count.get), min(count, key=count.get)))
                if max(count) > 14 or sizes not in ([1] * 5, [2] * 3, [3] * 2):
                    continue
                ranks = sorted(count)
                if 14 in count and 2 in count:
                    ranks = [1] + ranks[:-1]
                if ranks[-1] - ranks[0] + 1 != len(ranks):
                    continue
                top = ranks[-1]
                if n == 6:
                    found.add(Move("pairs" if len(count) == 3 else "triples", cards, top))
                else:
                    suited = len({c % 4 for c in cards if c != heart}) == 1
                    if suited:
                        found.add(Move("flush", cards, top))
                    if not suited or extra:
                        found.add(Move("straight", cards, top))
    return found


def _one(faces, kind, rank=None, level=2):
    hand = parse(faces)
    return next(m for m in legal(hand, level)
                if m.cards == hand and m.kind == kind and (rank is None or m.rank == rank))


class CardTests(unittest.TestCase):
    def test_all_subsets_oracle(self):
        fixtures = [
            ("♥2 ♥2 ♠3 ♣3 ♣3 ♠4 ♠5 ♠6", 2),
            ("♥7 ♥7 ♣A ♠A ♣2 ♠2 ♣3 ♠3", 7),
            ("♥A ♥A 小王 小王 大王 大王 ♠6 ♣6", 14),
            ("♠10 ♠J ♠Q ♠K ♠A ♠A ♥3", 3),
            ("♠7 ♣7 ♦7 ♥7 ♣8 ♦8 ♥8", 8),
        ]
        for faces, level in fixtures:
            cards = parse(faces)
            moves = legal(cards, level)
            with self.subTest(faces=faces):
                self.assertEqual(len(moves), len(set(moves)))
                self.assertSetEqual(set(moves), _brute(cards, level))
                self.assertNotIn(PASS, moves)
                for target in moves:
                    replies = legal(cards, level, target)
                    self.assertEqual(replies[0], PASS)
                    self.assertEqual(replies[1:], tuple(m for m in moves if beats(m, target, level)))

    def test_two_copies_and_rank_order(self):
        self.assertEqual(len(legal(parse("♠K ♠K"), 2)), 2)
        with self.assertRaises(ValueError):
            parse("♠K ♠K ♠K")
        for low, high in (("♠A", "♣9"), ("♥9", "小王"), ("小王", "大王")):
            self.assertTrue(beats(_one(high, "single"), _one(low, "single"), 9))
        self.assertEqual(legal(parse("♥9"), 9), (Move("single", (wild(9),), 9),))
        self.assertFalse(any(m.kind == "pair" for m in legal(parse("大王 ♥9"), 9)))
        self.assertEqual(len([m for m in legal(parse("♥9 ♥9"), 9) if m.kind == "pair"]), 13)

    def test_strict_sequence_windows(self):
        for cards, kind, end in (("♠A ♥2 ♠3 ♣4 ♦5", "straight", 5),
                                 ("♠A ♣A ♦2 ♣2 ♥3 ♠3", "pairs", 3),
                                 ("♠K ♣K ♦K ♣A ♥A ♠A", "triples", 14)):
            self.assertEqual(_one(cards, kind, level=7).rank, end)
        for cards in ("♣K ♠A ♠2 ♠3 ♣4", "♣A ♠2 ♠3 ♣4 小王"):
            self.assertNotIn("straight", {m.kind for m in legal(parse(cards), 7)})
        self.assertTrue(beats(_one("♠3 ♠4 ♣5 ♦6 ♠7", "straight"),
                              _one("♠2 ♠3 ♣4 ♦5 ♠6", "straight"), 6))
        self.assertTrue(beats(_one("♠9 ♠9 ♦9 ♣5 ♠5", "house"),
                              _one("♣8 ♣8 ♠8 大王 大王", "house"), 2))

    def test_bomb_ladder_and_declarations(self):
        bombs = [
            _one("大王", "single"), _one("♠3 ♠3 ♣3 ♦3", "bomb"),
            _one("♠2 ♠2 ♣2 ♦2", "bomb"), _one("♠3 ♠3 ♣3 ♣3 ♦3", "bomb"),
            _one("♠A ♠2 ♠3 ♠4 ♠5", "flush"), _one("♠10 ♠J ♠Q ♠K ♠A", "flush"),
            _one("♠3 ♠3 ♣3 ♣3 ♦3 ♥3", "bomb"),
            _one("♠3 ♠3 ♣3 ♣3 ♦3 ♦3 ♥3 ♥3 ♥2 ♥2", "bomb"),
            _one("小王 小王 大王 大王", "kings"),
        ]
        for lower, higher in combinations(bombs, 2):
            self.assertTrue(beats(higher, lower, 2))
            self.assertFalse(beats(lower, higher, 2))
        cards = parse("♥2 ♠3 ♠4 ♠5 ♠6")
        self.assertSetEqual({(a.kind, a.rank) for a in legal(cards, 2) if a.cards == cards},
                            {(k, r) for k in ("flush", "straight") for r in (6, 7)})
        self.assertEqual(legal(cards, 2, bombs[-1]), (PASS,))


class RefereeTests(unittest.TestCase):
    def test_pass_and_relay(self):
        state = State(tuple(parse(h) for h in ("♠K", "♠A", "♣3", "♦5")), 0)
        after = state.play(0)
        self.assertEqual(after.order, (0,))
        self.assertEqual(len(after.actions()), 2)  # An ace can be withheld.
        relay = after.play(0).play(0).play(0)
        self.assertEqual((relay.turn, relay.target, relay.leader, relay.passes), (2, None, None, 0))
        beaten = after.play(1).play(0).play(0)
        self.assertEqual(beaten.turn, 3)  # Seat 1 went out, its partner leads.
        self.assertIsNone(beaten.target)
        # The leader is still playing; the other three have all passed.
        ongoing = replace(state, hands=(parse("♠K ♣K"), *state.hands[1:]))
        again = ongoing.play(0).play(0).play(0).play(0)
        self.assertEqual(again.turn, 0)
        self.assertIsNone(again.target)

    def test_places_and_ace(self):
        for order, points in (((0, 2, 1, 3), 3), ((0, 1, 2, 3), 2), ((0, 1, 3, 2), 1)):
            end = replace(deal(4), turn=None, order=order)
            self.assertEqual(end.scores, (points, -points, points, -points))
            self.assertEqual(end.next_levels, (points + 2, 2))
            at_ace = replace(end, levels=(14, 3), level=14)
            self.assertEqual(at_ace.passed_ace, points > 1)
            if points > 1:
                with self.assertRaises(ValueError):
                    next_deal(at_ace, 21)
        with self.assertRaises(ValueError):
            next_deal(deal(4), 21)

    def test_tribute_ties_resistance_and_return(self):
        fresh = State(tuple(parse(h) for h in ("♣4 ♠8", "♥2 ♠A", "♠9 ♣K", "♠K ♦3")), 3)
        single = _tribute(fresh, (0, 3, 2, 1))
        self.assertEqual(single.turn, 1)
        self.assertEqual(single.hands[1], parse("♥2 ♣4"))
        self.assertEqual(single.hands[0], parse("♠8 ♠A"))
        double = _tribute(fresh, (0, 2, 3, 1))
        self.assertEqual([(e.giver, e.receiver) for e in double.tribute], [(1, 0), (3, 2)])
        tied = replace(fresh, hands=(*fresh.hands[:3], parse("♦A ♠3")))
        self.assertEqual(_tribute(tied, (0, 2, 3, 1)).turn, 1)
        for cards in (("大王 大王", "♠5 ♠6"), ("大王 ♥2", "大王 ♠A")):
            st = replace(fresh, hands=(fresh.hands[0], parse(cards[0]), fresh.hands[2], parse(cards[1])))
            resisted = _tribute(st, (0, 2, 1, 3))
            self.assertEqual((resisted.turn, resisted.resisted, resisted.tribute), (0, True, ()))
            self.assertEqual(resisted.hands, st.hands)
            self.assertEqual(_tribute(st, (0, 3, 2, 1)).resisted, cards[0] == "大王 大王")

    def test_series_conservation(self):
        st = deal(4800101)
        for seed in range(4800102, 4800110):
            self.assertEqual(tuple(map(len, st.hands)), (27,) * 4)
            self.assertCountEqual(sum(st.hands, ()), DECK)
            while st.turn is not None:
                self.assertLess(len(st.history), 432)
                st = st.play(policy.choose(st.observe(), "fast"))
            self.assertCountEqual(st.order, range(4))
            self.assertEqual(sum(st.scores), 0)
            played = tuple(c for _, m in st.history for c in m.cards)
            self.assertCountEqual(played + sum(st.hands, ()), DECK)
            if st.passed_ace:
                break
            st = next_deal(st, seed)


class InterfaceTests(unittest.TestCase):
    def test_public_only(self):
        state = deal(43)
        seat = state.turn
        hidden = list(state.hands)
        hidden[seat ^ 1], hidden[seat ^ 2] = hidden[seat ^ 2], hidden[seat ^ 1]
        alternate = replace(state, hands=tuple(hidden))
        self.assertEqual(state.observe(), alternate.observe())
        self.assertFalse({"hands", "seed", "state", "deck"} & {f.name for f in fields(Observation)})
        self.assertEqual(api.view(state, seat), api.view(alternate, seat))
        for method, arg in (("choose", "standard"), ("analyze", "net")):
            call = getattr(api, method)
            with patch.object(policy, method, wraps=getattr(policy, method)) as player:
                self.assertEqual(call(state, arg), call(alternate, arg))
                args = player.call_args.args
                self.assertIsInstance(args[0], Observation)
                self.assertNotIn(state, args)
        self.assertEqual(set(api.view(state, seat)), {"hand", "counts", "history", "roles", "prompt"})

    def test_actions_reports_and_replay(self):
        seed = 873000001
        st = api.new_game(seed)
        for bad in (-1, len(api.actions(st)), True, 0.5):
            with self.assertRaises(ValueError):
                api.play(st, bad)
        trace = []
        while (actor := api.turn(st)) is not None:
            moves = api.actions(st)
            self.assertEqual(len(moves), len({(m["label"], tuple(m["cards"])) for m in moves}))
            idx = api.choose(st, "standard" if actor % 2 else "fast")
            report = api.analyze(st, "net", idx)
            self.assertEqual(api.choose(st, "standard"), report["choice"])
            self.assertEqual(report["actions"][idx]["index"], idx)
            self.assertFalse(report["exact"])
            self.assertIn(api.analyze(st, "win")["choice"], range(len(moves)))
            json.dumps([report, moves, api.view(st, actor)], allow_nan=False)
            trace.append(idx)
            old = st
            st = api.play(st, idx)
            self.assertEqual(len(old.history) + 1, len(st.history))
            self.assertEqual(api.view(st, actor)["history"][-1], dict(seat=actor, **moves[idx]))
        self.assertEqual(api.actions(st), [])
        other = api.new_game(seed)
        for i in trace:
            other = api.play(other, i)
        self.assertEqual(st, other)
        json.dumps([api.info(), api.view(st, 0), api.result(st)], allow_nan=False)

    def test_lessons_and_regret(self):
        bank = api.lessons()
        self.assertEqual(len(bank), len({q["id"] for q in bank}))
        for q in bank:
            self.assertEqual(set(q), {"id", "title", "question", "hand", "options"})
            parse(" ".join(q["hand"]))
            answers = [api.grade(q["id"], i) for i in range(len(q["options"]))]
            self.assertEqual([i for i, a in enumerate(answers) if a["correct"]], answers[0]["best_indices"])
            self.assertTrue(any(a["correct"] for a in answers))
            self.assertTrue(any(not a["correct"] for a in answers))
            json.dumps([q, answers], allow_nan=False)
        self.assertEqual(api.grade("split", 0)["regret"], 3)
        self.assertEqual(api.grade("twoways", 2)["regret"], 0)
        with self.assertRaises(ValueError):
            api.grade("level", -1)

    def test_search_matches_unrestricted_dynamic_program(self):
        rng = Random(4810001)
        for _ in range(12):
            hand = tuple(sorted(rng.sample(DECK, 8)))
            search = LeadSearch(hand, 2)
            values = {(): 0}
            for n in range(1, len(hand) + 1):
                for subset in set(combinations(hand, n)):
                    def value(m):
                        rest = list(subset)
                        for c in m.cards:
                            rest.remove(c)
                        return 1 + values[tuple(rest)]
                    values[subset] = min(map(value, legal(subset, 2)))
                    self.assertEqual(search.minimum(subset), values[subset])


if __name__ == "__main__":
    unittest.main()
