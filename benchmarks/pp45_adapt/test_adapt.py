"""Scalar, independent checks for training labels, seat pairing and paired intervals."""
import unittest
from itertools import islice

import numpy as np

from benchmarks.pp45_transfer.data import scores
from benchmarks.pp45_transfer.duel import play
from benchmarks.pp45_transfer.trial import interval as dense_interval
from research.pp45.adapt import choose, episode, initial, inputs, situation, update
from research.pp45.rule_player import RulePlayer
from research.pp45.transfer import baseline, candidates
from pp45.engine import deal
from pp45.player import View
from .arena import ARMS, BONUSES, OPPONENTS, REPEATS, arena
from .train import OPT, load, quad, selected
from .trial import DEV, bootstrap, interval, protocol


def finish(start, seat, head, bonus, opponent):
    state = start
    while state.winner is None:
        v = View.from_state(state)
        if v.seat == seat:
            i = choose(v, bonus, head)
        elif opponent == "v8" and not situation(v):
            i = baseline(v, "v8")
        else:
            i = opponent(v) if opponent != "v8" else choose(v, bonus, head)
        state = state.play(v.actions[i])
    return state


class AdaptTests(unittest.TestCase):
    def test_initializations_same_before_training(self):
        models = load()
        head = initial(models, "tuned", 2, 1)
        old = initial(models, "old", 2, 1)
        cold = initial(models, "scratch", 2, 1)
        x = np.random.default_rng(2).normal(size=(12, len(head.hidden)))
        for h, b in ((head, 2), (old, 10)):
            np.testing.assert_allclose(h.gains(x), models["hyper"].bind(b).gains(x[:, :33]))
        self.assertEqual(cold.select(x), 0)
        previous = head.hidden.copy()
        new, steps = update(head, x, np.ones(len(x)), 123, **OPT)
        self.assertGreater(steps, 0)
        self.assertFalse(np.array_equal(previous, new.hidden))
        np.testing.assert_array_equal(previous, head.hidden)
        self.assertFalse(np.shares_memory(models["hyper"].hidden, head.hidden))

    def test_selfplay_labels_use_both_seats_and_same_deal(self):
        models = load()
        b = 2
        actor = RulePlayer(b, models["hyper"])
        head = initial(models, "tuned", b, 1)
        seats = set()
        for _, state in islice(selected(DEV[0]), 10):
            actual = list(episode(state, b, head, scores))
            n = 0
            while state.winner is None:
                v = View.from_state(state)
                ids = candidates(v)
                if len(ids) > 1 and not situation(v):
                    seats.add(v.seat)
                    values = [scores(play(state.play(v.actions[i]), (actor, actor)), b)[v.seat]
                              for i in ids]
                    x, y = actual[n]
                    np.testing.assert_array_equal(x, inputs(v, ids, True))
                    np.testing.assert_allclose(10 * y, np.subtract(values[1:], values[0]))
                    n += 1
                state = state.play(v.actions[actor(v)])
            self.assertEqual(n, len(actual))
        self.assertEqual(seats, {0, 1})

    def test_batched_matches_equal_scalar_plays(self):
        a = arena()
        models = load()
        changed = 0
        for _, start in islice(selected(DEV[0]), 5):
            paired = a.paired(start)
            for j, opponent in enumerate(OPPONENTS):
                grouped = [a.games(start, seat, opponent) for seat in (0, 1)]
                for i, b in enumerate(BONUSES):
                    ref = RulePlayer(b, models["hyper"])
                    other = ref if opponent == "zero" else "v8"
                    # Rotate across seeds so all arms run as individual strategies.
                    for k in range(len(ARMS)):
                        r = (k + i + j) % len(REPEATS)
                        index = (i * len(ARMS) + k) * len(REPEATS) + r
                        total = np.zeros(3, dtype=int)
                        for seat in (0, 1):
                            result = finish(start, seat, a.players[index], b, other)
                            self.assertEqual(grouped[seat][index], result)
                            base = finish(start, seat, ref.adapter, b, other)
                            total += (scores(result, b)[seat] - scores(base, b)[seat],
                                      int(result.winner == seat) - int(base.winner == seat),
                                      result.history != base.history)
                        np.testing.assert_array_equal(total, paired[j, i, k, r])
                        changed += total[2]
        self.assertGreater(changed, 0)

    def test_no_quad_and_unchanged_deals(self):
        state = next(s for s in map(deal, range(DEV[0], DEV[0] + 20))
                     if not any(map(quad, s.hands)))
        a = arena()
        self.assertFalse(a.paired(state).any())
        for opponent in OPPONENTS:
            for seat in (0, 1):
                ends = a.games(state, seat, opponent)
                for i, end in enumerate(ends):
                    self.assertEqual(end, ends[a.zero[i]])

    def test_sparse_statistics_and_protocol(self):
        protocol()
        x = np.array([-2, 4, 5, 7])
        sparse = interval(x, 200, 5)
        dense = dense_interval(np.pad(x, (0, 196)), 5)
        for k in dense:
            self.assertAlmostEqual(sparse[k], dense[k], delta=1e-7)
        self.assertEqual(bootstrap(x, 200, 2), bootstrap(np.pad(x, (0, 196)), 200, 2))
        self.assertEqual(bootstrap(x, 200, 2)["mean"], .035)


class CorrectionTests(unittest.TestCase):
    def test_ridge_solution(self):
        from .calibrate import correction
        rng = np.random.default_rng(8)
        x, y = rng.normal(size=(12, 5)), rng.normal(size=12)
        w = correction(x, y, 100)
        np.testing.assert_allclose(x.T @ (y - x @ w), 100 * w)
        np.testing.assert_array_equal(correction(x, np.zeros_like(y), 20), np.zeros(5))
        with self.assertRaises(ValueError):
            correction(x, y, 0)

    def test_residual_batched_plays_match_full_games(self):
        from .calibrate import PENALTIES, design
        from .followup import bank, outcomes
        models = load()
        changed = 0
        for _, start in islice(selected(DEV[0]), 18):
            for b in BONUSES:
                frozen = RulePlayer(b, models["hyper"])
                head, weights = bank(b)
                for seat, hand in enumerate(start.hands):
                    if not quad(hand):
                        continue
                    for opp in OPPONENTS:
                        ref, *ends = outcomes(start, seat, b, opp, PENALTIES)
                        other = frozen if opp == "zero" else "v8"
                        base = finish(start, seat, frozen.adapter, b, other)
                        self.assertEqual(base, ref)
                        for end, w in zip(ends, weights.reshape(len(ends), -1), strict=True):
                            state = start
                            while state.winner is None:
                                v = View.from_state(state)
                                ids = candidates(v)
                                if v.seat == seat and not situation(v) and len(ids) > 1:
                                    x = inputs(v, ids, True)
                                    delta = design(head, x)[0] @ w
                                    gains = head.gains(x[:, :33]) + delta
                                    move = ids[np.argmax([0., *gains])]
                                elif opp == "v8" and v.seat != seat and not situation(v):
                                    move = baseline(v, "v8")
                                else:
                                    move = frozen(v)
                                state = state.play(v.actions[move])
                            self.assertEqual(end, state)
                            changed += int(end != ref)
        self.assertGreater(changed, 0)
