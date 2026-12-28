"""Examine the fitted target policy and replay both types of counterfactual games."""
from itertools import islice
import unittest

import numpy as np

from benchmarks.pp45_transfer.duel import play
from research.pp45 import learned_kl as learner
from research.pp45.rule_player import RulePlayer
from . import arena, examples, fit, path, train, trial
from .design import BONUSES, GRID, PAIRS, SANITY, TEACH, TEST, base, exclusions, read


class Tests(unittest.TestCase):
    def test_gain_signal_and_constant_context(self):
        x = np.zeros((2, 4, 3, 4))
        x[:, :, :, 2] = np.array([-1., 1., -1., 1.])[None, :, None]
        y = np.zeros((2, 4, 3, 2))
        y[..., 1] = x[..., 2]
        model = learner.learn(x, y)
        for j in range(4):
            scores = learner.predict(model, "dynamic", 0, 0, x[0, j, 0])
            self.assertEqual(int(scores.argmax()), j % 2)
        for m in ("global", "rule", "stage"):
            self.assertEqual(int(learner.predict(model, m, 0, 0).argmax()), 0)
        offsets = np.arange(24).reshape(2, 4, 3, 1)
        self.assertEqual(model, learner.learn(x, y + offsets))
        with self.assertRaises(ValueError):
            learner.predict(model, "dynamic", 0, 0, np.full(4, np.nan))

    def test_learning_means_and_shrinkage(self):
        data = fit.read()
        matrix = np.asarray(data["totals"], dtype=float)
        self.assertEqual(data["selected"]["global"], fit.choose(matrix.mean(axis=(0, 1, 2))))
        self.assertEqual(data["selected"]["rule"], fit.choose(matrix.mean(axis=(1, 2))))
        for j in range(len(BONUSES)):
            values = matrix[j].mean(axis=0)
            self.assertEqual(data["selected"]["stage"][j], fit.choose(values + values.mean(axis=0)))
        actions = examples.load()["carry"]
        for block in np.moveaxis(actions, 1, -1).reshape(-1, actions.shape[1]):
            np.testing.assert_array_equal(np.bincount(block), np.full(len(GRID), 4))

    def test_blind_deal_partitions(self):
        seen = set()
        for span in (TEACH, *TEST):
            excluded = exclusions(span)
            batches = list(arena.blocks(span, excluded))
            seeds = [s for group in batches for s in group]
            self.assertEqual(len(seeds), span[1] - len(excluded))
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertTrue(seen.isdisjoint(seeds))
            self.assertTrue(set(seeds).isdisjoint(excluded))
            seen.update(seeds)

    def test_controls_equal_previous_trainer(self):
        prior = base.train_group((BONUSES[0], read()["sessions"][0]))
        group = train.load()[0]
        self.assertEqual(prior["deals"], group["deals"])
        for current, previous in (("standard", "target"), ("fixed", "fixed")):
            self.assertEqual(group["weights"][current], prior["weights"][previous])
            self.assertEqual([r["data"] for r in group["batches"][current]],
                             [r["data"] for r in prior["batches"][previous]])

    def test_crossed_intervals_keep_zeros_and_group_effects(self):
        x = np.full((8, 12), 2 * len(BONUSES))
        def ci(matrix, n):
            return trial.crossed(matrix, n, .01, 1000, 7591)
        self.assertEqual(ci(x, 8)["low"], 1.)
        self.assertEqual(ci(x, 12), ci(np.pad(x, ((0, 4), (0, 0))), 12))
        x[:, 6:] *= -1
        self.assertLess(ci(x, 8)["low"], 0)
        self.assertGreater(ci(x, 8)["high"], 0)
        self.assertEqual(ci(np.zeros((0, 12), dtype=int), 8)["high"], 0.)

    def test_teacher_and_duel_indices_agree_with_full_games(self):
        trial.verify()
        model = base.load()["hyper"]
        teacher, engine = fit.simulator(), trial.simulator()
        runs = train.load()
        sources = examples.load()["weights"]
        totals = [0, 0]
        stream = base.selected(SANITY[0])
        states = [s for _, s in islice(stream, 24)]
        states.append(next(s for _, s in stream if all(map(arena.quad, s.hands))))
        states.append(next(s for s in map(arena.deal, range(SANITY[0], SANITY[0]+64))
                           if not any(map(arena.quad, s.hands))))
        for i, state in enumerate(states):
            label, comparisons = teacher.paired(state), engine.paired(state)
            for j, b in enumerate(BONUSES):
                ref = RulePlayer(b, model)
                head = model.bind(b)
                ids = (j, i % 24, (i+j) % 4, (i+2*j) % len(GRID))
                actor = base.Policy(b, head, sources[ids])
                a, c = play(state, (actor, ref)), play(state, (ref, actor))
                net = base.scores(a, b)[0] + base.scores(c, b)[1]
                self.assertEqual(0 if label is None else label[ids][:3].sum(), net)
                totals[0] += int(net != 0)
                for k, pair in enumerate(PAIRS):
                    r = (i + j + k) % 12
                    group = runs[r * len(BONUSES) + j]
                    self.assertEqual(group["bonus"], b)
                    left, right = [ref if m == "reference" else base.Policy(b, head, group["weights"][m])
                                   for m in pair]
                    first, second = play(state, (left, right)), play(state, (right, left))
                    diff = arena.components(first, 0, b) - arena.components(second, 0, b)
                    row = np.zeros(4) if comparisons is None else comparisons[j, k, r]
                    np.testing.assert_array_equal(row, diff)
                    totals[1] += int(diff[:3].sum() != 0)
        self.assertGreater(min(totals), 0)

    def test_matched_final_target_indexing(self):
        policies = train.load()
        controls = path.inputs()["groups"]
        engine = path.simulator()
        model = base.load()["hyper"]
        for i, (_, state) in enumerate(islice(base.selected(SANITY[0]), 12)):
            outcome = engine.paired(state)
            for j, b in enumerate(BONUSES):
                r = i * len(BONUSES) + j
                g, control = policies[r], controls[r]
                for m in ("stage", "dynamic"):
                    self.assertEqual(control["targets"][m], g["batches"][m][-1]["target"])
                weights = g["weights"] | control["weights"]
                for k, pair in enumerate(path.PAIRS):
                    left, right = (base.Policy(b, model.bind(b), weights[m]) for m in pair)
                    first, second = play(state, (left, right)), play(state, (right, left))
                    diff = arena.components(first, 0, b) - arena.components(second, 0, b)
                    row = np.zeros(4) if outcome is None else outcome[j, k, i]
                    np.testing.assert_array_equal(row, diff)
