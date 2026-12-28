"""Numerical, isolation, and independent scalar replay checks."""
from unittest import TestCase
import json

import numpy as np

from . import arena, replication, train, trial
from .design import AUDIT, FAST, FRESH, MARGIN, PAIRS, PRIMARY, REFERENCES, RULES, SEEDS, SOURCE, TIME, deal, keys, prev, sf
from pp45.engine import State
from pp45.player import View
from research.pp45.anchored import encoding
from research.pp45.transfer import candidates


class Tests(TestCase):
    def test_settlement_features(self):
        for seat in (0, 1):
            for n in (1, 7, 15):
                hands = ((), (3,)*n)
                for end in (State(hands, bombs=(1, 2)), State(hands[::-1], bombs=(0, 2))):
                    y = sf.outcomes(end, seat)
                    self.assertEqual(int(seat == end.winner), y[3])
                    for r in (*RULES, SOURCE):
                        self.assertEqual(r.scores(end, r.bomb)[seat], y[:3]@sf.price(r))

    def test_gradient_and_impossible_event(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(8, 47))
        x[:4, 1] = 1.
        p = sf.prepare(x)
        y = rng.normal(size=(len(x), 4))
        y[:, 3] = np.arange(len(x)) % 2
        params = [rng.normal(0, .1, shape) for shape in ((50, 5), (5,), (5, 4), (4,))]
        def loss():
            z = sf.predict_raw(p, params)[1]
            return (.5*((z[:, :3]-y[:, :3])**2).sum() -
                    np.log(np.where(y[:, 3], z[:, 3], 1-z[:, 3])).sum())/len(y)
        grad = sf.gradients(p, y, params)
        for w, g in zip(params, grad, strict=True):
            direction = rng.normal(size=w.shape)
            w += 1e-6*direction
            high = loss()
            w -= 2e-6*direction
            low = loss()
            w += 1e-6*direction
            self.assertAlmostEqual((high-low)/2e-6, float((g*direction).sum()), places=6)
        self.assertTrue(np.all(sf.predict(x, params)[4:, 2] == 0))

    def test_features_and_source_trajectory(self):
        source = json.loads(train.NETWORK.read_bytes())
        self.assertEqual(source["previous_trace"], json.loads(train.old.AUX.read_bytes())["data"])
        self.assertTrue(set(FRESH).isdisjoint(prev.RULES))
        for key in keys(AUDIT[0])[:24]:
            v = View.from_state(deal(key))
            ids = candidates(v)
            if len(ids) > 1:
                x = sf.inputs(v, ids, True)
                h = train.source()[0].bind(5)
                _, phi = encoding(v, h, ids)
                np.testing.assert_allclose(phi[1:], sf.representation(x, h))
                gains, _, _ = sf.value(x, train.network(), h, np.zeros(140), RULES[0], mix=0)
                np.testing.assert_allclose(gains, h.gains(x[:, :33]))

    def test_focus_filter(self):
        self.assertFalse(sf.changed(np.array([0., 1.]), np.array([1., 2.])))
        self.assertTrue(sf.changed(np.array([.01, 0]), np.array([0, .01])))
        self.assertTrue(sf.changed(np.array([0., 5]), np.array([0., .1])))
        rows = {(g["rule"], g["first"], g["kind"]): g["logs"] for g in train.load()["runs"]}
        for r in RULES:
            for s in SEEDS:
                a, b, c = (rows[r.key, s, m] for m in ("focus", "free", "all"))
                self.assertEqual(a[0]["data"], b[0]["data"])
                self.assertLess(a[0]["extra"], c[0]["extra"])

    def test_paired_summary(self):
        a = np.full((9, 8), 2, dtype=int)
        self.assertEqual(trial.crossed(a, 9, 600)["mean"], 1)
        self.assertEqual(trial.crossed(a, 14, 600), trial.crossed(np.pad(a, ((0,5), (0,0))), 14, 600))
        a[:, 4:] = -2
        self.assertLess(trial.crossed(a, 9, 600)["lower95"], 0)
        self.assertGreater(trial.crossed(a, 9, 600)["high"], 0)
        ids = np.array([1])
        rows = np.zeros((1, *arena.SHAPE[:-1], 4), dtype="<i2")
        rows[0, -1, 3, :, 1] = 2
        summary = trial.batch_report(0, [1, 2], ids, rows)
        self.assertEqual(summary["net"][RULES[-1].key][trial.name(PAIRS[3])], .5)

    def test_joint_test_requires_all_rules(self):
        data = {r.key: {trial.name(p): {m: dict(lower_gate=-v, lower95=.01)
                              for m, v in MARGIN.items()} for p in PAIRS} for r in RULES}
        self.assertTrue(trial.gates(data)["improved"])
        data[RULES[1].key][trial.name(PRIMARY)]["net"]["lower95"] = 0
        self.assertFalse(trial.gates(data)["improved"])
        data[RULES[-1].key][trial.name((FAST[0], REFERENCES[-1]))]["win"]["lower_gate"] = -.001
        self.assertEqual(trial.gates(data)["earliest"], FAST[1])

    def test_scalar_replay(self):
        bank = train.heads()
        self.check_duels(bank, arena.simulator(), PAIRS)

    def test_fresh_retraining_assignment(self):
        bank = train.heads()
        data = json.loads(replication.FILE.read_bytes())
        self.assertTrue(set(SEEDS).isdisjoint(data["starts"]))
        for row in data["runs"]:
            seed = SEEDS[data["starts"].index(row["first"])]
            for name, w in row["weights"].items():
                bank[row["rule"], seed, arena.bank_key(name)] = np.asarray(w)
        self.check_duels(bank, replication.simulator(), replication.MATCHES)

    def check_duels(self, bank, engine, pairs):
        players = {(r, m, s): arena.scalar(bank, r, m, s) for r in RULES for m in arena.NAMES for s in SEEDS}
        def game(start, r, pair, seed):
            s = start
            while s.winner is None:
                v = View.from_state(s)
                idx = players[r, pair[v.seat], seed](v)
                s = s.play(v.actions[idx])
            return np.array([r.scores(s, r.bomb)[0], int(s.winner == 0)])
        count = 0
        cases = keys(AUDIT[0])[:16] + keys(TIME[0])[:2]
        for i, key in enumerate(cases):
            s = deal(key)
            delta = engine.paired(s)
            for j, r in enumerate(RULES):
                for pair in pairs:
                    k = PAIRS.index(pair)
                    run = (i+j+k) % len(SEEDS)
                    a, b = (game(s, r, p, SEEDS[run]) for p in (pair, pair[::-1]))
                    row = np.zeros(4) if delta is None else delta[j, k, run]
                    np.testing.assert_array_equal([row[:3].sum(), row[3]], a-b)
                    count += int(a[0] != b[0])
        self.assertGreater(count, 0)
