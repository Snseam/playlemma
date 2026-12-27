"""Check KL schedules, reference reconstruction, gradients and independent complete matches."""
from itertools import islice
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.pp45_transfer.duel import play
from research.pp45.anchored import WIDTH, Policy, encoding, improve, log_policy, objective, pack
from research.pp45.dynamic import penalties, protection, update
from research.pp45.rule_player import RulePlayer
from research.pp45.transfer import candidates
from pp45.engine import deal
from pp45.player import View
from . import arena, matched
from .arena import PAIRS, R, SHAPE, matches, quad
from .train import BONUSES, MODES, SEEDS, load, read, scores, selected
from .trial import SANITY, crossed, plan, summarize


class DynamicTests(unittest.TestCase):
    def test_rescaling_matches_kl_and_preserves_controls(self):
        ref = log_policy(np.array([[2., 1., -1e9], [.1, -.5, .6]]))
        delta = np.array([[0., 1., 0.], [1., 2., -1.]])
        target = matched.drift(ref, delta, 1.)
        self.assertAlmostEqual(matched.match(ref, delta * 2, target), .5)
        self.assertAlmostEqual(matched.match(ref, delta * .5, target), 2.)
        with self.assertRaises(ValueError):
            matched.match(ref, np.zeros_like(delta), target)
        factors = np.ones((len(BONUSES), len(MODES), R))
        factors[:, 1:] = np.arange(factors[:, 1:].size).reshape(factors[:, 1:].shape) + 2.
        simulator = arena.Matches()
        before = simulator.weights.copy()
        with patch.object(arena, "matches", return_value=simulator):
            matched.initialize(factors)
        for i, j, k in np.ndindex(factors.shape):
            row = j * R + k
            np.testing.assert_array_equal(simulator.weights[i, row], before[i, row] * factors[i, j, k])
        np.testing.assert_array_equal(simulator.weights[:, -1], before[:, -1])

    def test_matching_aligns_sparse_deals(self):
        def data(keys, values):
            scores = np.repeat(np.array(values)[:, None], R, axis=1) * (2 * len(BONUSES))
            return np.array(keys), {p: scores for p in matched.PAIRS}, "example"
        raw = data([1, 3], [1, 20])
        calibrated = data([3, 4], [20, 2])
        result = matched.summarize(raw, calibrated, 8)
        for item in result["comparisons"].values():
            self.assertEqual(item["change"], crossed(data([1, 4], [-1, 2])[1][matched.PAIRS[0]], 8))
            self.assertEqual(item["change"]["mean"], .125)

    def test_batch_mean_and_ties(self):
        x = np.array([.5, .1, .9, .5, .3, .7, .8])
        a, b, c, d = [penalties(x, mode, 571) for mode in MODES]
        for beta in (a, b, c, d):
            self.assertAlmostEqual(beta.mean(), 2)
            self.assertTrue(.5 <= beta.min() <= beta.max() <= 3.5)
        self.assertEqual(b[0], b[3])
        np.testing.assert_array_equal(np.sort(c), np.sort(b))
        np.testing.assert_array_equal(b + d, 2 * a)
        self.assertEqual(b[1], .5)
        self.assertEqual(b[2], 3.5)
        np.testing.assert_array_equal(penalties(np.ones(10), "dynamic", 1), np.full(10, 2.))
        with self.assertRaises(ValueError):
            penalties(np.array([np.nan]), "dynamic", 0)

    def test_padding_and_rule_reconstruction(self):
        model = load()["hyper"]
        cases = []
        actor = RulePlayer(1, model)
        for _, s in islice(selected(SANITY[0]), 24):
            while s.winner is None:
                v = View.from_state(s)
                ids = candidates(v)
                if len(ids) > 1:
                    cases.append((v, ids))
                s = s.play(v.actions[actor(v)])
        self.assertGreater(len({len(ids) for _, ids in cases}), 1)
        examples = [(*encoding(v, model.bind(1), ids), np.zeros(len(ids))) for v, ids in cases]
        ref, x, y = pack(examples)
        actual = protection(ref, x, model.bind(10).output)
        for i, (v, ids) in enumerate(cases):
            p, q = [np.exp(log_policy(encoding(v, model.bind(b), ids)[0])) for b in (1, 10)]
            tv = abs(p - q).sum() / 2
            gap = sorted(p)[-1] - sorted(p)[-2]
            np.testing.assert_allclose([a[i] for a in actual], [(1 - tv) * gap, tv, gap], atol=1e-12)
        np.testing.assert_allclose(protection(ref, x, model.bind(1).output)[1], 0, atol=1e-12)

    def test_fixed_parity_and_per_decision_gradients(self):
        rng = np.random.default_rng(883)
        examples = [(rng.normal(size=n), rng.normal(size=(n, WIDTH)), rng.normal(size=n))
                    for n in (2, 3, 5, 2, 4)]
        batch = pack(examples)
        w = rng.normal(size=WIDTH) * .02
        settings = dict(rate=.012, steps=16)
        np.testing.assert_array_equal(improve(w, batch, 2, **settings),
                                      update(w, batch, np.full(5, 2.), **settings))
        beta = penalties(rng.random(5), "dynamic", 571)
        value, grad, _ = objective(w, batch, beta[:, None])
        singles = [objective(w, pack([e]), b) for b, e in zip(beta, examples, strict=True)]
        self.assertAlmostEqual(value, np.mean([s[0] for s in singles]))
        np.testing.assert_allclose(grad, np.mean([s[1] for s in singles], axis=0), atol=1e-12)
        with self.assertRaises(ValueError):
            update(w, batch, beta[:, None], **settings)

    def test_whole_deal_resampling(self):
        data = np.full((6, R), 2 * len(BONUSES), dtype=int)
        result = crossed(data, 6)
        self.assertEqual([result[k] for k in ("mean", "low", "high")], [1.] * 3)
        self.assertEqual(crossed(data, 100), crossed(np.pad(data, ((0, 94), (0, 0))), 100))
        self.assertEqual(crossed(np.zeros((0, R), dtype=int), 200)["high"], 0.)
        data[:, R // 2:] *= -1
        ci = crossed(data, 6)
        self.assertLess(ci["low"], 0.)
        self.assertGreater(ci["high"], 0.)
        paired = np.zeros((1, len(BONUSES), len(PAIRS), R, 4), dtype=int)
        paired[:, :, 0, :, :] = [3, 0, -1, 1]
        report = summarize(paired, 10)["matches"]["dynamic_vs_fixed"]
        self.assertAlmostEqual(report["net"]["mean"], .1)
        self.assertAlmostEqual(report["win_delta"]["mean"], .05)

    def test_all_matchups_against_scalar_play(self):
        plan()
        model = load()["hyper"]
        actors = {(r["mode"], r["bonus"], r["seed"]):
                  Policy(r["bonus"], model.bind(r["bonus"]), r["weights"]) for r in read()}
        simulator = matches()
        stream = selected(SANITY[0])
        states = [s for _, s in islice(stream, R)]
        states.append(next(s for _, s in stream if all(map(quad, s.hands))))
        states.append(next(s for s in map(deal, range(SANITY[0], SANITY[0] + 32))
                           if not any(map(quad, s.hands))))
        changed = 0
        for i, state in enumerate(states):
            ends = {k: end for keys, end in simulator.games(state) for k in keys}
            self.assertEqual(len(ends), np.prod(SHAPE))
            paired = simulator.paired(state)
            for j, b in enumerate(BONUSES):
                for k, pair in enumerate(PAIRS):
                    r = (i + j + k) % R
                    players = tuple(RulePlayer(b, model) if m == "reference" else actors[m, b, SEEDS[r]]
                                    for m in pair)
                    net = wins = 0
                    for seat in (0, 1):
                        s = play(state, players if not seat else players[::-1])
                        key = np.ravel_multi_index((j, k, r, seat), SHAPE)
                        self.assertEqual(s, ends[key])
                        net += scores(s, b)[seat]
                        wins += int(s.winner == seat)
                    values = np.zeros(4) if paired is None else paired[j, k, r]
                    self.assertEqual(net, values[:3].sum())
                    self.assertEqual(wins - 1, values[3])
                    changed += int(net != 0)
        self.assertGreater(changed, 0)
