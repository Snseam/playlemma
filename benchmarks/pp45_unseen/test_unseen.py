"""Score accounting, training isolation, independent scalar replay and statistical gates."""
from itertools import islice
from unittest import TestCase

import numpy as np

from benchmarks.pp45_adapt.train import selected
from research.pp45.adapt import choose
from research.pp45.anchored import Policy, WIDTH
from research.pp45.unseen import Rule, collect, event_scores, offset
from pp45.engine import State, deal
from pp45.player import View
from . import arena, feasibility, train, trial
from .design import FAST, MARGIN, PAIRS, PROFILE, REFERENCES, RULES, SEEDS, SOURCE, read, verify


class Tests(TestCase):
    def test_terminal(self):
        for seat in (0, 1):
            for n in (1, 14, 15):
                hands = ((), (3,) * n)
                end = State(hands if seat == 0 else hands[::-1], bombs=(1, 2))
                self.assertEqual(end.scores, SOURCE.scores(end, 10))
                sign = 1-2*seat
                self.assertEqual(event_scores(end, 10)[0], sign*10*(n == 15))
                for r in RULES:
                    net = sign * (n+r.extra*(n == 15)) - r.bomb
                    self.assertEqual(r.scores(end, r.bomb), (net, -net))
        with self.assertRaises(ValueError):
            SOURCE.scores(deal(3), 10)
        with self.assertRaises(ValueError):
            SOURCE.scores(end, 5)
        for args in ((3, True), (5, -1), (11, 15)):
            with self.assertRaises(ValueError):
                Rule(*args)

    def test_partition(self):
        verify()
        splits = list(read().values())
        self.assertTrue(all(a["stop"] <= b["first"] for a, b in zip(splits, splits[1:])))
        for row in splits:
            if not row["quad"]:
                self.assertEqual(row["count"], row["stop"]-row["first"]-len(row["exclude"]))
        self.assertNotIn(SOURCE, RULES)

    def test_sparse_and_group_uncertainty(self):
        data = np.ones((9, 8), dtype=int)*2
        self.assertEqual(trial.crossed(data, 9, 500)["mean"], 1)
        self.assertEqual(trial.crossed(data, 14, 500), trial.crossed(np.pad(data, ((0,5),(0,0))), 14, 500))
        data[:, :4] = -2
        self.assertLess(trial.crossed(data, 9, 500)["low"], 0)
        self.assertGreater(trial.crossed(data, 9, 500)["high"], 0)
        self.assertEqual(trial.crossed(data[:0], 14, 500)["low"], 0)

    def test_pooled_batch_keeps_matchup_axis(self):
        rows = np.zeros((1, *arena.SHAPE[:-1], 4), dtype="<i2")
        rows[0, -1, 2, :, 1] = 2
        out = trial.inspect_batch(*PROFILE, np.array([PROFILE[0]]), rows)["net"]
        self.assertEqual(len(out), len(PAIRS))
        self.assertEqual(out[trial.name(PAIRS[2])], 1/(len(RULES)*PROFILE[1]))
        self.assertEqual(sum(out.values()), out[trial.name(PAIRS[2])])

    def test_no_averaging_past_failures(self):
        row = {k: {"lower_gate": -tol} for k, tol in MARGIN.items()}
        self.assertTrue(trial.clears(row))
        row["win"]["lower_gate"] -= .000001
        self.assertFalse(trial.clears(row))
        results = {r.key: {trial.name((m, a)): dict(passed=True) for m in FAST for a in REFERENCES}
                   for r in RULES}
        results[RULES[-1].key]["zero_vs_kl4096"]["passed"] = False
        self.assertEqual(trial.gates(results), dict(zero=False, kl256=True, kl1024=True))

    def test_kl_anchor_includes_event_shift(self):
        r = RULES[-1]
        head = train.load()["hyper"].bind(r.bomb)
        shift = offset(r, train.event())
        self.assertTrue(shift.any())
        self.assertFalse(offset(RULES[0], train.event()).any())
        deals = [(PROFILE[0]+i-1, state) for i, state in islice(selected(PROFILE[0]), 12)]
        (logp, phi, _), _ = collect(deals, r, head, shift, np.zeros(WIDTH))
        raw = 10 * (phi[:, :, :32] @ head.output) + phi @ shift
        legal = logp > -1e8
        np.testing.assert_allclose((logp-logp[:, :1])[legal], raw[legal], atol=1e-10)

    def test_training_prefix_and_reference(self):
        rows = train.policy_data()["runs"]
        for a, b in zip(rows[1::3], rows[2::3], strict=True):
            self.assertEqual(a["logs"][0]["data"], b["logs"][0]["data"])
            self.assertNotEqual(a["logs"][1]["data"], b["logs"][1]["data"])

    def test_impossible_shutout_duels(self):
        engine = feasibility.Diagnostic()
        reps = train.load()["hyper"]
        event = train.event()
        changed = 0
        for _, s in islice(selected(PROFILE[0]), 128):
            result = engine.paired(s)
            for i, r in enumerate(feasibility.CHANGED):
                head = reps.bind(r.bomb)
                zero = Policy(r.bomb, head, offset(r, event))
                ends = []
                for seat in (0, 1):
                    state = s
                    while state.winner is None:
                        v = View.from_state(state)
                        impossible = all(len(h) < 15 for h in state.hands)
                        idx = choose(v, r.bomb, head) if v.seat == seat and impossible else zero(v)
                        state = state.play(v.actions[idx])
                    ends.append(state)
                a, b = ends
                expected = [r.scores(a, r.bomb)[0]-r.scores(b, r.bomb)[0],
                            b.winner-a.winner, int(a.history != b.history)]
                np.testing.assert_array_equal(expected, np.zeros(3) if result is None else result[i])
                changed += expected[2]
        self.assertGreater(changed, 0)

    def test_scalar_games(self):
        models, weights, event = train.load(), train.heads(), train.event()
        def play(s, r, actors, seed):
            while s.winner is None:
                v = View.from_state(s)
                m = actors[s.turn]
                b = 10 if m == "old" else r.bomb
                head = models["direct" if m == "direct" else "hyper"].bind(b)
                if m in ("direct", "old", "hyper") or m.startswith("scratch"):
                    idx = choose(v, b, weights[r.key, seed, m] if m.startswith("scratch") else head)
                else:
                    w = offset(r, event) if m == "zero" else weights[r.key, seed, m]
                    idx = Policy(b, head, w)(v)
                s = s.play(v.actions[idx])
            return np.array([r.scores(s, r.bomb)[0], int(s.winner == 0)])
        engine = arena.simulator()
        examples = [s for _, s in islice(selected(PROFILE[0]), 18)]
        examples.append(next(s for s in map(deal, range(PROFILE[0], PROFILE[0]+100))
                             if not any(map(arena.quad, s.hands))))
        changed = 0
        for i, s in enumerate(examples):
            delta = engine.paired(s)
            for j, r in enumerate(RULES):
                for k, pair in enumerate(PAIRS):
                    run = (i+j+k) % len(SEEDS)
                    seed = SEEDS[run]
                    ref = play(s, r, pair, seed)-play(s, r, pair[::-1], seed)
                    row = np.zeros(4) if delta is None else delta[j, k, run]
                    np.testing.assert_array_equal([row[:3].sum(), row[3]], ref)
                    changed += int(ref[0] != 0)
        self.assertGreater(changed, 0)
