"""Offline tournament checks. External weights are optional for the data-only tests."""
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha1, sha256
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.doudizhu import championship, fpdou, hyper, perfect, residual, v7, v7_audit, v7_lock
from benchmarks.doudizhu import v7_bid, v7_play
from benchmarks.doudizhu.open_weights import CACHE, bundle
from projects.doudizhu import rules as r


def catalog():
    """All rank multisets that could be an action from a hand of at most 20 cards."""
    c = Counter(r.DECK)
    yield r.ROCKET
    yield r.PASS
    for rank, n in c.items():
        for k, kind in enumerate(("single", "pair", "triple", "bomb")[:n], 1):
            yield r.Move(kind, rank, (rank,)*k)
        if n >= 3:
            yield from r._wings(c, (rank,)*3, "triple_one", 1, 1)
            yield from r._wings(c, (rank,)*3, "triple_pair", 1, 2)
        if n == 4:
            yield from r._wings(c, (rank,)*4, "four_two", 2, 1)
            yield from r._wings(c, (rank,)*4, "four_pairs", 2, 2)
    for kind, width, minimum in (("straight", 1, 5), ("pairs", 2, 3), ("plane", 3, 2)):
        for b in r._runs(c, width, minimum):
            if len(b) <= 20:
                yield r.Move(kind, b[-1], b)
            if kind == "plane" and len(b) <= 15:
                yield from r._wings(c, b, "plane_one", len(b)//3, 1)
            if kind == "plane" and len(b) <= 12:
                yield from r._wings(c, b, "plane_pair", len(b)//3, 2)


def synthetic_view(hand):
    # Synthetic leading view for tactical and masking checks only.
    hand = r.parse(hand)
    return r.View(0, hand, (len(hand), 16, 17), 0, hand[:3], 1, (), None, None, r.legal(hand))


class PublicTournament(unittest.TestCase):
    def test_auction_hides_bottom_and_other_seats(self):
        g = r.deal(81008726)
        hands = list(g.hands)
        other = (g.turn + 1) % 3
        bottom = hands[other][:3]
        hands[other] = tuple(sorted(hands[other][3:] + g.bottom))
        h = replace(g, hands=tuple(hands), bottom=bottom)
        self.assertNotEqual(g.bottom, h.bottom)
        self.assertEqual(g.actor(), h.actor())
        local, glob = v7_bid.opening(g.actor())
        self.assertTrue((local[:, 4] == 5).all())
        self.assertEqual(glob[5], 3)
        self.assertEqual(local[:, 0].sum(), 17)
        self.assertEqual(local[:, 7].sum(), 37)
        bid = g.step(2)
        self.assertEqual(v7_bid.public_bids(bid.actor()), (3, 1, [3], 2))
        self.assertEqual([m.rank for m in bid.actions()], [0, 3])
        with self.assertRaises(ValueError):
            v7_bid.opening(g.step(3).actor())

    @unittest.skipUnless((CACHE/"hd-net.pt").exists(), "public network not cached")
    def test_repeated_hint_only_advances_real_choice(self):
        state = r.deal(81010001)
        p = v7_bid.BidPolicy()
        out = StringIO()
        with redirect_stdout(out), patch("builtins.input", side_effect=["?", "?", "3"]):
            index = v7_play.human(state.actor(), p, v7_play.game.actions(state))
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[-2], lines[-1])
        self.assertEqual(index, 3)
        self.assertEqual(p.actor.times, [0])
        v = state.step(index).actor()
        self.assertIn(p.choose(v), range(len(v.actions)))
        self.assertEqual(p.actor.times[:2], [0, 1])

    def test_frozen_schedule(self):
        v7_lock.verify(Path(championship.__file__))
        start = v7_lock.FIRST
        keys = [(s, m) for s in range(start, start+2048) for m in v7_lock.rivals(s)]
        self.assertEqual(Counter(m for s, m in keys), v7_lock.SCHEDULE)
        self.assertEqual(len(set(keys)), 5120)
        for seed in (start+2048, 78673001, 79843001):
            with self.assertRaises(ValueError):
                v7_lock.rivals(seed)

    def test_every_action_has_a_unique_prefix_free_sequence(self):
        moves = list(catalog())
        self.assertEqual(len(moves), 26065)
        self.assertEqual(len(set(m.cards for m in moves)), len(moves))
        words = sorted(hyper.tokens(m) for m in moves)
        self.assertTrue(all(0 <= i < 134 for w in words for i in w))
        self.assertFalse(any(a == b[:len(a)] for a, b in zip(words, words[1:])))
        self.assertEqual(sum(not v7_audit.shared(m) for m in moves), 1425)
        self.assertTrue(v7_audit.shared(r.ROCKET))

    @unittest.skipUnless((CACHE/"fpdou.zip").exists(), "reference data not cached")
    def test_upstream_dictionary_and_codec(self):
        ref = json.loads((v7_audit.HERE / "perfectdou_validation.json").read_text())
        for path, checks in ref["matches"].items():
            name = path.replace("perfectdou/env/", "fpdou/env/").replace("perfectdou/model/", "baselines/")
            b = bundle(name)
            self.assertEqual(sha256(b).hexdigest(), checks["sha256"])
            self.assertEqual(sha1(f"blob {len(b)}\0".encode()+b).hexdigest(), checks["upstream_blob"])
        self.assertEqual(len(perfect.vocabulary()), 27472)
        for move in catalog():
            self.assertEqual(perfect.supported(move.cards), v7_audit.shared(move))
        v = synthetic_view("3333XY")
        cropped, idx = championship.available(v, "PerfectDou")
        self.assertEqual([v.actions[i] for i in idx], list(cropped.actions))
        self.assertEqual(len(cropped.actions), len(v.actions)-1)
        self.assertIn(r.ROCKET, cropped.actions)
        for name in ("ResNet", "FPDou-score", "FPDou-winrate"):
            self.assertIs(v, championship.available(v, name)[0])

    def test_hidden_redistribution_invariance(self):
        for seed in range(81003101, 81003105):
            g = r.deal(seed).step(3)
            for _ in range(9):
                seat = g.turn
                a, b = (seat+1)%3, (seat+2)%3
                hands = list(g.hands)
                # Never relocate a card known to be in the landlord's hand.
                i, j = (next(k for k, rnk in enumerate(hands[s]) if rnk not in g.bottom)
                        for s in (a, b))
                while hands[a][i] == hands[b][j] or hands[b][j] in g.bottom:
                    j += 1
                x, y = list(hands[a]), list(hands[b])
                x[i], y[j] = y[j], x[i]
                hands[a], hands[b] = tuple(sorted(x)), tuple(sorted(y))
                other = replace(g, hands=tuple(hands))
                self.assertNotEqual(other.hands, g.hands)
                v, w = g.actor(), other.actor()
                self.assertEqual(v, w)
                self.assertEqual(perfect.observation(v), perfect.observation(w))
                self.assertTrue(all(not hand for hand in perfect.observation(v)["all_handcards"].values()))
                for encode in (hyper.observation, fpdou.inputs,
                               lambda t: residual.observation(t, range(len(t.actions)))):
                    for l, rr in zip(encode(v), encode(w), strict=True):
                        np.testing.assert_array_equal(l, rr)
                g = g.step(0)

    def test_overrides_detect_later_tokens_and_reset(self):
        v = synthetic_view("33345")
        triples = [i for i, m in enumerate(v.actions) if m.kind == "triple_one"]
        logits = np.zeros(134)
        logits[41] = 2
        logits[1] = 1
        with patch.object(hyper.Actor, "step", return_value=logits):
            actor = hyper.Actor()
            self.assertEqual(actor.choose(v, [triples[1]]), triples[1])
            self.assertTrue(actor.overridden)
            self.assertEqual(actor.choose(v), triples[0])
            self.assertFalse(actor.overridden)
            with self.assertRaises(ValueError):
                actor.choose(replace(v, seat=2))
        v = synthetic_view("44XY")
        idx, reason = v7.lines(v)
        self.assertEqual(v.actions[idx[0]], r.ROCKET)
        self.assertEqual(reason, "locked_multiplier")

    @unittest.skipUnless((CACHE/"hd-net.pt").exists(), "public network not cached")
    def test_temporal_attention_and_nonmonotone_history(self):
        actor = hyper.Actor()
        v = r.deal(81003100).step(3).actor()
        local, glob, _ = hyper.observation(v)
        for t in (0, 3, 48, 63, 64, 67, 131):
            logits = actor.step(local, glob, t)
            self.assertEqual(len(logits), 134)
            self.assertTrue(np.isfinite(logits).all())
            self.assertTrue(all(t - i < 64 for i in actor.times))
        self.assertEqual(actor.times, [131])
        with self.assertRaises(ValueError):
            actor.step(local, glob, 131)
        with self.assertRaises(ValueError):
            hyper.Actor().choose(r.deal(81003100).actor())

    def test_adjudicator_rejects_score_and_legality_errors(self):
        seed = 81003011
        g = r.deal(seed)
        while g.landlord is None:
            g = g.step(int(g.turn == seed%3))
        turns, trace = [0, 0], []
        while g.turn is not None:
            turns[int(g.turn != g.landlord)] += 1
            trace.append(0)
            g = g.step(0)
        game = dict(landlord=g.landlord, turns=turns, actions=trace, excluded=[0, 0],
                    bombs=0, scores=r.settle(g)["scores"], time_ns=[1, 1], overrides={})
        v7_audit.replay(seed, "ResNet", 0, game)
        for corrupt in (dict(scores=[0, 0, 0]), dict(actions=[-1]), dict(bombs=1),
                        dict(time_ns=[0, 5]), dict(excluded=[1, 0])):
            with self.assertRaises(ValueError):
                v7_audit.replay(seed, "ResNet", 0, {**game, **corrupt})


if __name__ == "__main__":
    unittest.main()
