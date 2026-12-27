"""Independent checks for the learner, the scorer and shared-prefix games."""
import unittest
from itertools import islice

import numpy as np

from research.pp45.transfer import baseline, loss_grad
from research.pp45.rule_player import RulePlayer
from research.rule_variants import ending
from research.pp45.bonus import prepare
from pp45.engine import State, deal, parse
from pp45.player import View
from .data import PLAN, endings, scores, split_of
from .duel import play
from .train import load
from .trial import adapters, matches


class TransferTests(unittest.TestCase):
    def test_locked_rule_and_exact_routing(self):
        models = load()
        a = RulePlayer(1, models["hyper"])
        b = RulePlayer(2, models["direct"])
        with self.assertRaises(ValueError):
            play(deal(PLAN["dev"]["first"]), (a, b))
        with self.assertRaises(ValueError):
            a.adapter.output[0] = 0
        saved = a.adapter.hidden.copy()
        models["hyper"].hidden[:] = 0
        np.testing.assert_array_equal(a.adapter.hidden, saved)
        for v in islice(endings("dev"), 12):
            for actor in (a, b):
                self.assertEqual(actor(v), prepare(v).evaluate(actor.bonus)[0])

    def test_no_quad_reuse_matches_independent_plays(self):
        models = load()
        pairs = [(RulePlayer(b, models["hyper"]), RulePlayer(b, models["direct"]))
                 for b in PLAN["dev"]["bonuses"]]
        checked = 0
        for n in range(12):
            state = deal(PLAN["dev"]["first"] + n)
            if all(h.count(r) < 4 for h in state.hands for r in h):
                checked += 1
                expected = play(state, pairs[0])
                for a, b in pairs:
                    self.assertEqual(play(state, (a, b)), expected)
                    self.assertEqual(play(state, (b, a)), expected)
        self.assertGreater(checked, 0)

    def test_disjoint_inputs(self):
        rules, seeds, hands = set(), set(), set()
        for split, spec in PLAN.items():
            keys = set(range(spec["first"], spec["first"] + spec["deals"]))
            self.assertTrue(seeds.isdisjoint(keys) and rules.isdisjoint(spec["bonuses"]))
            seeds.update(keys)
            rules.update(spec["bonuses"])
            for v in endings(split):
                self.assertNotIn(v.hand, hands)
                self.assertEqual(split_of(v.hand), split)
                hands.add(v.hand)
        self.assertEqual(len(hands), sum(spec["endings"] for spec in PLAN.values()))

    def test_conditional_weights_and_gradients(self):
        rng = np.random.default_rng(805)
        models = load()
        for kind, m in models.items():
            x = rng.normal(size=(6, len(m.hidden)))
            z, y = np.linspace(-1, 0, len(x)), rng.normal(size=len(x))
            loss, grads = loss_grad(m, x, z, y)
            scores = [m.bind(2 * i).gains(row) / 10 for i, row in enumerate(x)]
            self.assertAlmostEqual(loss, np.mean((scores - y) ** 2))
            for p, g in zip((m.hidden, m.bias, m.output, m.rule), grads, strict=True):
                direction = rng.normal(size=p.shape)
                original = p.copy()
                p[:] = original + 1e-6 * direction
                plus = loss_grad(m, x, z, y)[0]
                p[:] = original - 1e-6 * direction
                minus = loss_grad(m, x, z, y)[0]
                p[:] = original
                self.assertAlmostEqual((plus - minus) / 2e-6, (g * direction).sum(), places=6)
            np.testing.assert_array_equal(m.bind(10).output, m.output)
            self.assertEqual(np.array_equal(m.bind(0).output, m.output), kind == "direct")
            for invalid in (-1, 11, True, 1.5):
                with self.assertRaises(ValueError):
                    m.bind(invalid)

    def test_settlement_and_terminal_oracle(self):
        # Winner can lose net points. Covered bombs are already excluded by the referee.
        finished = State(((), parse("3")), bombs=(0, 1))
        self.assertEqual(finished.winner, 0)
        self.assertEqual(scores(finished, 10), finished.scores)
        self.assertEqual(scores(finished, 2), (-1, 1))
        self.assertEqual(scores(State((parse("3456789TJQKA234"), ()), bombs=(1, 0)), 3),
                         (-27, 27))
        for v in islice(endings("dev"), 8):
            for b in PLAN["dev"]["bonuses"]:
                self.assertEqual(prepare(v).evaluate(b)[1], ending(v, b))

    def test_shared_prefix_matches_independent_full_games(self):
        arms = adapters(load(), PLAN["dev"]["bonuses"])
        spec = PLAN["dev"]
        branched = 0
        for n in range(spec["deals"]):
            start = deal(spec["first"] + n)
            for seat in (0, 1):
                grouped = list(matches(start, seat, arms))
                if len(grouped) < 2:
                    continue
                branched += 1
                for keys, result in grouped:
                    for key in keys:
                        state, actor = start, arms[key]
                        while state.winner is None:
                            v = View.from_state(state)
                            if v.seat == seat:
                                i = actor.choose(v) if actor else baseline(v)
                            else:
                                i = baseline(v, "v8")
                            state = state.play(v.actions[i])
                        self.assertEqual(state, result)
                if branched == 4:
                    return
        self.fail("Expected four branching development games")
