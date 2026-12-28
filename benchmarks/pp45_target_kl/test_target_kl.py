"""Check training feedback, reference measurements and scalar seat-swapped results."""
from itertools import islice
import unittest

import numpy as np

from benchmarks.pp45_kl.train import train_one
from benchmarks.pp45_transfer.duel import play
from pp45.engine import deal
from research.pp45.anchored import WIDTH, Policy, improve, objective, pack
from research.pp45.rule_player import RulePlayer
from research.pp45.target_kl import ATTEMPTS, MAX_BETA, MIN_BETA, adjust
from . import arena, audit, replication, split, train, trial


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1127)
        self.w = np.zeros(WIDTH)
        self.batch = pack([(rng.normal(size=m), rng.normal(size=(m, WIDTH)), rng.normal(size=m))
                           for m in (2, 4, 5, 2, 3, 5, 2, 3)])
        self.opt = dict(rate=.012, steps=16)

    def test_feedback_restarts_and_selects_closest(self):
        fixed = adjust(self.w, self.batch, target=None, **self.opt)
        np.testing.assert_array_equal(fixed.weights, improve(self.w, self.batch, 2, **self.opt))
        for scale in (.5, 2):
            target = fixed.kl * scale
            fit = adjust(self.w, self.batch, target=target, **self.opt)
            self.assertEqual(fit.trials[1][0], 2 / scale)
            self.assertLessEqual(len(fit.trials), ATTEMPTS)
            self.assertEqual((fit.beta, fit.kl), min(fit.trials, key=lambda t: abs(t[1] - target)))
            for beta, kl in fit.trials:
                self.assertTrue(MIN_BETA <= beta <= MAX_BETA)
                w = improve(self.w, self.batch, beta, **self.opt)
                self.assertAlmostEqual(kl, objective(w, self.batch, 0)[2])
            np.testing.assert_array_equal(fit.weights, improve(self.w, self.batch, fit.beta, **self.opt))
        self.assertTrue(np.all(self.w == 0))

    def test_invalid_and_unreachable_targets(self):
        for value in (-1, 0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                adjust(self.w, self.batch, target=value, **self.opt)
        with self.assertRaises(ValueError):
            adjust(self.w, self.batch, target=.02, relative=np.ones(1), **self.opt)
        no_features = (self.batch[0], np.zeros_like(self.batch[1]), self.batch[2])
        fit = adjust(self.w, no_features, target=.02, **self.opt)
        self.assertEqual(fit.trials[-1][0], MIN_BETA)
        self.assertAlmostEqual(fit.kl, 0)
        self.assertEqual(fit.beta, 2)

    def test_equal_returns_do_not_create_drift(self):
        ref, features, rewards = self.batch
        for constant in (np.zeros_like(rewards), np.where(ref > -1e8, rewards[:, :1], 0)):
            fit = adjust(self.w, (ref, features, constant), target=.02, **self.opt)
            np.testing.assert_array_equal(fit.weights, self.w)
            self.assertEqual(fit.kl, 0)
            self.assertEqual(len(fit.trials), 1)

    def test_audit_unweighted_kl(self):
        relative = np.linspace(.25, 1.75, len(self.batch[0]))
        fit = adjust(self.w, self.batch, target=.02, relative=relative, **self.opt)
        row = audit.metrics(*self.batch[:2], fit.weights, .02)
        self.assertAlmostEqual(row["kl"], fit.kl)
        self.assertAlmostEqual(row["error"], abs(fit.kl / .02 - 1))
        self.assertEqual(audit.metrics(*self.batch[:2], self.w, .02)["changed"], 0)

    def test_fixed_policy_and_calibration_against_original(self):
        group = train.read()[0]
        old = train_one((group["bonus"], group["seed"], 2))
        np.testing.assert_array_equal(old["weights"], group["weights"]["fixed"])
        self.assertEqual([x["train_kl"] for x in old["batches"]],
                         [round(x["kl"], 9) for x in group["batches"]["fixed"]])
        stream = train.selected(group["seed"])
        model = train.load()["hyper"].bind(group["bonus"])
        w = self.w
        for i in range(1, train.ROUNDS + 1):
            deals = [(group["seed"] + n - 1, s) for n, s in islice(stream, train.DEALS)]
            batch, _ = train.collect(deals, group["bonus"], model, w)
            w = improve(w, batch, 2, rate=train.RATE / np.sqrt(i), steps=train.STEPS)
        result = objective(np.asarray(group["weights"]["posthoc"]), batch, 0)[2]
        self.assertAlmostEqual(result, train.TARGETS[group["bonus"]], places=8)

    def test_pairing_against_scalar_games(self):
        trial.verify()
        model = train.load()["hyper"]
        actors = {(g["bonus"], g["seed"], m): Policy(g["bonus"], model.bind(g["bonus"]), w)
                  for g in train.read() for m, w in g["weights"].items()}
        refs = {b: RulePlayer(b, model) for b in train.BONUSES}
        stream = train.selected(train.SANITY[0])
        states = [s for _, s in islice(stream, len(train.SEEDS))]
        states.append(next(s for _, s in stream if all(map(arena.quad, s.hands))))
        states.append(next(s for s in map(deal, range(train.SANITY[0], train.SANITY[0] + 32))
                           if not any(map(arena.quad, s.hands))))
        changed = 0
        engine = arena.matches()
        for i, state in enumerate(states):
            ends = {k: end for keys, end in engine.games(state) for k in keys}
            self.assertEqual(len(ends), np.prod(arena.SHAPE))
            pairs = engine.paired(state)
            for j, b in enumerate(train.BONUSES):
                for k, pair in enumerate(train.PAIRS):
                    r = (i + j + k) % len(train.SEEDS)
                    players = tuple(refs[b] if m == "reference" else actors[b, train.SEEDS[r], m]
                                    for m in pair)
                    net = wins = 0
                    for seat in (0, 1):
                        s = play(state, players if not seat else players[::-1])
                        self.assertEqual(ends[np.ravel_multi_index((j, k, r, seat), arena.SHAPE)], s)
                        net += train.scores(s, b)[seat]
                        wins += int(s.winner == seat)
                    row = np.zeros(4) if pairs is None else pairs[j, k, r]
                    self.assertEqual(row[:3].sum(), net)
                    self.assertEqual(row[3], wins - 1)
                    changed += net != 0
        self.assertGreater(changed, 0)

    def test_sparse_sign_and_denominator(self):
        data = np.zeros((1, *arena.SHAPE[:-1], 4), dtype=np.int16)
        data[:, :, 0] = [3, -15, 8, 1]
        sparse = trial.summarize(data, 10, pooled=True)["matches"]["target_vs_fixed"]
        self.assertEqual(sparse["joint_net"]["mean"], -.2)
        self.assertEqual(sparse["joint_win_delta"]["mean"], .05)
        self.assertEqual(sparse["positive_groups"], 0)
        self.assertAlmostEqual(sum(sparse["components"].values()), -.2)
        dense = np.pad(data, [(0, 9)] + [(0, 0)] * 4)
        self.assertEqual(sparse, trial.summarize(dense, 10, pooled=True)["matches"]["target_vs_fixed"])

    def test_replication_roles_and_exclusions(self):
        config, groups = split.read()
        seed = config["exclude"][0]
        self.assertEqual(len(replication.chunk((seed, 1))[0]), 0)
        engine, bonuses, pairs, _ = replication.tournament()
        model = train.load()["hyper"]
        states = [s for _, s in islice(train.selected(train.SANITY[0]), 12)]
        for i, state in enumerate(states):
            outcome = engine.paired(state)
            for j, b in enumerate(train.BONUSES):
                group = groups[i * len(train.BONUSES) + j]
                self.assertEqual((b, config["training_seeds"][i]), (group["bonus"], group["seed"]))
                actors = {m: Policy(b, model.bind(b), w) for m, w in group["weights"].items()}
                left = actors["double" if b <= 2 else "half"]
                for k, opponent in enumerate(("target", "fixed")):
                    right = actors[opponent]
                    first, second = play(state, (left, right)), play(state, (right, left))
                    net = train.scores(first, b)[0] + train.scores(second, b)[1]
                    wins = int(first.winner == 0) + int(second.winner == 1)
                    row = np.zeros(4) if outcome is None else outcome[bonuses, pairs][j, k, i]
                    self.assertEqual(row[:3].sum(), net)
                    self.assertEqual(row[3], wins - 1)
