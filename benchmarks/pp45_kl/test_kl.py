"""Policy derivatives, scope, self-play accounting, batched matches and deal resampling."""
from itertools import islice
from random import Random
import unittest

import numpy as np

from benchmarks.pp45_adapt import train as old
from benchmarks.pp45_adapt.calibrate import design
from benchmarks.pp45_adapt.followup import bank, freeze_plan, PENALTIES
from research.pp45.adapt import choose, inputs, situation
from research.pp45.anchored import (WIDTH, Policy, encoding, improve, log_policy,
                                     objective, pack, rollouts)
from research.pp45.rule_player import RulePlayer
from research.pp45.transfer import baseline, candidates
from pp45.engine import deal
from pp45.player import View
from .arena import ARMS, OPPONENTS, R, STRIDE, arena, empty_drift
from .train import BONUSES, SEEDS, load, records, selected, scores
from .trial import DEV, SCALE, simultaneous, summary


def independent(state, seat, b, opponent, actor):
    frozen = RulePlayer(b, load()["hyper"])
    while state.winner is None:
        v = View.from_state(state)
        if v.seat == seat:
            i = actor(v)
        elif opponent == "v8" and not situation(v):
            i = baseline(v, "v8")
        else:
            i = frozen(v)
        state = state.play(v.actions[i])
    return state


class KLTests(unittest.TestCase):
    def test_expected_gradient_and_padding(self):
        rng = np.random.default_rng(118)
        examples = [(rng.normal(size=n), rng.normal(size=(n, WIDTH)), rng.normal(size=n))
                    for n in (2, 5, 3, 2)]
        batch = pack(examples)
        w = rng.normal(size=WIDTH) * .04
        u = rng.normal(size=WIDTH) / np.sqrt(WIDTH)
        for beta in (0, 2, 64):
            value, grad, kl = objective(w, batch, beta)
            plus = objective(w + 1e-6 * u, batch, beta)[0]
            minus = objective(w - 1e-6 * u, batch, beta)[0]
            self.assertAlmostEqual((plus - minus) / 2e-6, u @ grad, places=7)
            offsets = np.arange(len(examples))[:, None]
            np.testing.assert_allclose(grad, objective(w, (*batch[:2], batch[2] + offsets), beta)[1])
            single = [objective(w, pack([ex]), beta) for ex in examples]
            self.assertAlmostEqual(value, np.mean([s[0] for s in single]))
            self.assertAlmostEqual(kl, np.mean([s[2] for s in single]))
            self.assertGreater(kl, 0)
        self.assertAlmostEqual(objective(np.zeros(WIDTH), batch, 64)[2], 0)
        self.assertAlmostEqual(objective(w, batch, 0)[0] - objective(w, batch, 2)[0], 2 * kl)
        np.testing.assert_allclose(np.exp(log_policy(np.array([1e5, 1e5]))), [.5, .5])

    def test_penalty_opposes_drift_and_training_is_local(self):
        phi = np.zeros((2, WIDTH))
        phi[1, 0] = 1
        batch = pack([(np.zeros(2), phi, np.array([0, 1]))])
        zero = np.zeros(WIDTH)
        a, b = [improve(zero, batch, beta, rate=.05, steps=20) for beta in (0, 12)]
        self.assertGreater(a[0], b[0])
        self.assertGreater(b[0], 0)
        self.assertFalse(zero.any())
        head = load()["hyper"].bind(2)
        actor = Policy(2, head, a)
        a[:] = 0
        self.assertNotEqual(actor.weights[0], 0)
        with self.assertRaises(ValueError):
            actor.weights[0] = 1
        with self.assertRaises(ValueError):
            Policy(2, head, np.zeros(3))

    def test_frozen_encoder_and_selfplay_labels(self):
        b = 2
        model = load()["hyper"]
        original = RulePlayer(b, model)
        actor = Policy(b, model.bind(b), np.zeros(WIDTH))
        seats = set()
        for n, start in islice(selected(DEV[0]), 12):
            seed = 731 + n
            played = list(rollouts(start, actor, seed, scores))
            state, rng = start, Random(seed)
            steps = []
            while state.winner is None:
                v = View.from_state(state)
                self.assertEqual(actor(v), original(v))
                ids = candidates(v)
                action = actor.act(v, rng)
                if not situation(v) and len(ids) > 1:
                    steps.append((state, ids, action))
                    x = inputs(v, ids, True)
                    phi, prior = design(original.adapter, x)
                    logits, features = encoding(v, actor.head, ids)
                    np.testing.assert_allclose(logits[1:], prior)
                    np.testing.assert_allclose(features[1:], phi)
                state = state.play(v.actions[action])
            branches = Random(seed ^ 0x53C7129)
            for (s, ids, action), (_, _, rewards) in zip(steps, played, strict=True):
                seats.add(s.turn)
                for i, reward in zip(ids, rewards, strict=True):
                    end = state if action == i else s.play(s.actions()[i])
                    while end.winner is None:
                        v = View.from_state(end)
                        end = end.play(v.actions[actor.act(v, branches)])
                    self.assertEqual(reward, scores(end, b)[s.turn])
        self.assertEqual(seats, {0, 1})

    def test_vectorized_vs_independent_matches(self):
        runs = {(r["bonus"], r["beta"], r["first"]): r["weights"] for r in records()}
        tuned = old.trained()
        previous = PENALTIES.index(freeze_plan()["penalty"])
        model = load()["hyper"]
        simulator = arena()
        drift = empty_drift()
        changes = 0
        for n, start in islice(selected(DEV[0]), 8):
            totals = simulator.paired(start, drift)
            for j, opp in enumerate(OPPONENTS):
                grouped = [simulator.games(start, seat, opp, empty_drift()) for seat in (0, 1)]
                for k, b in enumerate(BONUSES):
                    ref = RulePlayer(b, model)
                    for i, name in enumerate(ARMS):
                        r = (n + j + i + k) % R
                        if name == "previous-full":
                            head = tuned[old.key("tuned", b, old.REPEATS[r], 1024)]
                            def actor(v):
                                return choose(v, b, head)
                        elif name == "previous-ridge":
                            actor = Policy(b, model.bind(b), bank(b)[1][previous, r])
                        else:
                            actor = Policy(b, model.bind(b), runs[b, int(name.split("-")[1]), SEEDS[r]])
                        shift = np.zeros(3, dtype=int)
                        for seat in (0, 1):
                            result = independent(start, seat, b, opp, actor)
                            base = independent(start, seat, b, opp, ref)
                            self.assertEqual(result, grouped[seat][k * STRIDE + 1 + i * R + r])
                            self.assertEqual(base, grouped[seat][k * STRIDE])
                            shift += (scores(result, b)[seat] - scores(base, b)[seat],
                                      int(result.winner == seat) - int(base.winner == seat),
                                      int(result.history != base.history))
                        np.testing.assert_array_equal(shift, totals[j, k, i, r, [0, 1, 5]])
                        changes += shift[2]
        self.assertGreater(changes, 0)
        self.assertTrue((drift[:, 0] > 0).all())
        self.assertTrue((drift[:, 1:] >= 0).all())

    def test_zero_deals_and_disjointness(self):
        state = next(s for s in map(deal, range(DEV[0], DEV[0] + 32))
                     if not any(map(old.quad, s.hands)))
        self.assertFalse(arena().paired(state, empty_drift()).any())
        x = np.array([-6, 4, 10, 1])
        self.assertEqual(simultaneous(x, 100), simultaneous(np.pad(x, (0, 96)), 100))
        self.assertAlmostEqual(simultaneous(x, 100)["mean"], 9 / (100 * SCALE))
        from .trial import plan
        plan()
        first = {}
        for run in records():
            key = (run["bonus"], run["first"])
            digest = run["batches"][0]["data"]
            self.assertEqual(first.setdefault(key, digest), digest)
        self.assertEqual(len(first), len(SEEDS) * len(BONUSES))

    def test_reference_distribution_and_independent_pairing(self):
        # One positive seat outcome for every rule and replica; other deals unchanged.
        rows = np.zeros((1, len(OPPONENTS), len(BONUSES), len(ARMS), R, 6), dtype=int)
        rows[0, 0, :, 1, :, :] = [4, 1, 3, 0, 1, 1]
        d = empty_drift()
        d[:, 0] = 2
        d[:, 1:] = .125
        report = summary(rows, d, 10, ARMS[1])
        result = report["against"]["reference"][ARMS[1]]
        self.assertEqual(result["net"]["mean"], .2)
        self.assertEqual(result["win"]["mean"], .05)
        self.assertEqual(report["kl"][ARMS[1]], .0625)
        self.assertEqual(report["vs_unpenalized"]["reference"]["mean"], .2)
        self.assertEqual(report["vs_unpenalized"]["v8"]["mean"], 0)
        rows[0, 0, 0, 1, 0, 2] += 1
        with self.assertRaises(ValueError):
            summary(rows, d, 10)


class FreshDuelTests(unittest.TestCase):
    def test_mapping_both_seats_and_terminal_components(self):
        from benchmarks.pp45_adapt.breakdown import components
        from benchmarks.pp45_transfer.duel import play
        from . import duel

        actors = {(r["bonus"], r["first"], r["beta"]): r["weights"] for r in duel.read_runs()}
        base = load()["hyper"]
        simulator = duel.Matches()
        stream = selected(DEV[0])
        starters = [s for _, s in islice(stream, 10)]
        starters.append(next(s for _, s in stream if all(map(old.quad, s.hands))))
        starters.append(next(s for s in map(deal, range(DEV[0], DEV[0] + 32))
                             if not any(map(old.quad, s.hands))))
        different = 0
        for n, state in enumerate(starters):
            expanded = {i: end for which, end in simulator.games(state) for i in which}
            self.assertEqual(len(expanded), np.prod(duel.SHAPE))
            paired = simulator.paired(state)
            for j, b in enumerate(BONUSES):
                for pair in range(len(duel.PAIRS)):
                    r = (n + j + pair) % duel.R
                    seed = duel.SEEDS[r]
                    anchored, free = [Policy(b, base.bind(b), actors[b, seed, k]) for k in (2, 0)]
                    ref = RulePlayer(b, base)
                    match = ((anchored, free), (anchored, ref), (free, ref))[pair]
                    tally = np.zeros(4)
                    for seat in (0, 1):
                        end = play(state, match if seat == 0 else match[::-1])
                        index = np.ravel_multi_index((j, pair, r, seat), duel.SHAPE)
                        self.assertEqual(expanded[index], end)
                        tally += components(end, seat, b)
                    tally[-1] -= 1
                    expected = np.zeros(4) if paired is None else paired[j, pair, r]
                    np.testing.assert_array_equal(tally, expected)
                    different += int(np.any(tally))
        self.assertGreater(different, 0)
