"""Synthetic games only. No training records, model snapshots or gate deals on disk."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from random import Random
import unittest
from unittest.mock import patch

from engines.guandan import policy, rerank, stage
from evolution import gd_cycle, gd_gate, gd_native, gd_policy as gd
from projects.guandan.cards import Move, PASS, legal, parse
from projects.guandan.game import deal


def _record():
    state = deal(8723811, 7)
    moves = []
    while state.turn is not None:
        moves.append(policy.greedy(state.observe()))
        state = state.play(moves[-1])
    return dict(seed=8723811, level=7, team=int(state.scores[0] > 0), moves=moves)


class _Referee:
    """Deny training code access to anything except the public referee interface."""

    def __init__(self, state):
        self.__state = state

    @property
    def turn(self):
        return self.__state.turn

    @property
    def scores(self):
        return self.__state.scores

    def observe(self):
        return self.__state.observe()

    def play(self, index):
        return _Referee(self.__state.play(index))


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = gd.baseline()
        cls.record = _record()
        cls.windows = []
        selfplay = gd._selfplay

        def collect(*args):
            for w, j, score in selfplay(*args):
                cls.windows.append(w)
                yield w, j, score
            cls.calibration = args[-1]

        with patch.object(gd, "_selfplay", collect):
            cls.trained = gd.fit(cls.parent, [], 57)

    def test_original_v2_and_distinct_actions(self):
        models, stats, proxy = self.trained
        self.assertEqual(len(models), 2)
        self.assertEqual(stats["external_games"], 0)
        self.assertEqual(stats["proxy_source"], "selfplay_greedy")
        self.assertGreaterEqual(stats["selfplay_games"], 26)
        self.assertLessEqual(stats["selfplay_positions"], 6 * stats["selfplay_games"])
        self.assertEqual(stats["selfplay_pairs"], stats["selfplay_positions"])
        self.assertGreater(stats["candidate_disagreements"], 0)
        self.assertEqual(len(stats["calibration"]), len(models))
        policies = [self.parent, *models, proxy]
        signatures = [[] for _ in policies]
        for level in range(2, 15):
            state = deal(2347821 + level, level)
            while state.turn is not None:
                obs = state.observe()
                expected = policy.choose(obs, "standard", "net")
                for model, picks in zip(policies, signatures, strict=True):
                    action = gd.choose(obs, model)
                    self.assertIs(type(action), int)
                    self.assertIn(action, range(len(obs.moves)))
                    if (len(obs.moves) == 1 or len(obs.hand) < 2
                            or (len(obs.order) == 2 and obs.order[0] ^ 2 == obs.order[1])
                            or any(len(m.cards) == len(obs.hand) for m in obs.moves)):
                        self.assertEqual(action, expected)
                    picks.append(action)
                self.assertEqual(signatures[0][-1], expected)
                state = state.play(expected)
        self.assertEqual(len(set(map(tuple, signatures))), 4)

    def test_stage_changes_are_actual_decisions(self):
        models, stats, proxy = self.trained
        self.assertEqual(set(stats["stages"]), {"opening", "middle", "endgame"})
        for phase, counts in stats["stages"].items():
            picks = []
            for w in self.windows:
                if w.phase == phase:
                    obs = w.state.observe()
                    self.assertEqual(stage.name(obs), phase)
                    baseline = gd.choose(obs, self.parent)
                    self.assertEqual(w.options[w.chosen], baseline)
                    picks.append([baseline, *(gd.choose(obs, m) for m in [*models, proxy])])
            self.assertEqual(len(picks), counts["selfplay_positions"])
            self.assertGreater(len(picks), 0)
            actual = [sum(row[k] != row[0] for row in picks) for k in (1, 2, 3)]
            self.assertGreater(actual[2], 0)
            self.assertEqual(counts["candidate_changes"], actual[:2])
            self.assertEqual(counts["proxy_changes"], actual[2])
            self.assertEqual(counts["candidate_disagreements"],
                             sum(row[1] != row[2] for row in picks))

    def test_calibration_counts_actual_eligible_decisions(self):
        models, stats, _ = self.trained
        for model, meta in zip(models, stats["calibration"], strict=True):
            self.assertGreater(sum(meta["changes"].values()), 0)
            for phase, menus in self.calibration.items():
                self.assertEqual(len(menus), stats["stages"][phase]["calibration_positions"])
                self.assertGreater(len(menus), stats["stages"][phase]["selfplay_positions"])
                n = sum(gd._pick(gd._coeff(model, phase), xs) != old for xs, old in menus)
                self.assertEqual(meta["changes"][phase], n)
                self.assertLessEqual(n * 100, meta["cap_percent"] * len(menus))
        self.assertEqual([m["cap_percent"] for m in stats["calibration"]], [1, 2])

    def test_phase_isolation_including_old_all_stage_parent(self):
        base = self.parent["schema"]
        legacy = dict(self.parent, schema=gd.stage_schema(base))
        legacy["weights"] = [1., *self.parent["weights"][1:]]
        for i, phase in enumerate(stage.NAMES):
            model = dict(legacy, schema=gd.phased_schema(legacy["schema"]), weights=[0.] * 60)
            model["weights"][20 * i] = 1.
            self.assertEqual(gd.base_schema(model["schema"]), base)
            self.assertEqual(gd.phased_schema(model["schema"]), model["schema"])
            for w in self.windows:
                obs = w.state.observe()
                self.assertEqual(gd.choose(obs, legacy), w.options[1])
                self.assertEqual(gd.choose(obs, model), w.options[int(phase == w.phase)])
                self.assertEqual(gd._window(w.state, obs, model).chosen, int(phase == w.phase))

    def test_frozen_legacy_actions_and_zero_stage_weights(self):
        # Digest captured before the all-stage change. All six policies see the
        # same 252 public decisions on three complete V2 trajectories.
        traces = [[] for _ in range(6)]
        weights = [float(2 if i == 0 else i % 5 - 2) for i in range(len(rerank.FEATURES))]
        for level in (2, 7, 14):
            state = deal(2347821 + level, level)
            while state.turn is not None:
                obs = state.observe()
                for j, base in enumerate((gd.baseline(), gd.challenger(), gd.challenger(True))):
                    zero = dict(base, schema=gd.stage_schema(base["schema"]))
                    legacy = dict(base, weights=weights)
                    expected, fitted = gd.choose(obs, base), gd.choose(obs, legacy)
                    self.assertEqual(gd.choose(obs, zero), expected)
                    if len(obs.hand) > 9:
                        self.assertEqual(fitted, expected)
                        if w := gd._window(state, obs, legacy):
                            self.assertEqual(w.options[w.chosen], fitted)
                    else:
                        self.assertEqual(gd.choose(obs, dict(zero, weights=weights)), fitted)
                    traces[2 * j].append(expected)
                    traces[2 * j + 1].append(fitted)
                state = state.play(traces[0][-1])
        self.assertEqual(sha256(json.dumps(traces).encode()).hexdigest(),
                         "32c548a7b91afe78317035b28c27e5b55b67462e7c6be670f4a72e96c92283c9")

    def test_native_registry_and_guard_against_large_hand_search(self):
        obs = deal(7129, 2).observe()
        self.assertTrue(gd_native.BASES)
        for schema, player in gd_native.BASES.items():
            self.assertIs(gd._BASES[schema], player)
            model = dict(gd.baseline(), schema=gd.stage_schema(schema))
            self.assertEqual(gd.base_schema(model["schema"]), schema)
            self.assertEqual(gd.stage_schema(model["schema"]), model["schema"])
            # Keep this test independent of compiled inference libraries.
            with patch.dict(gd._BASES, {schema: lambda view: len(view.moves) - 1}), \
                    patch.object(policy, "LeadSearch", side_effect=AssertionError), \
                    patch.object(rerank, "candidates", side_effect=AssertionError), \
                    patch.object(rerank, "contrasts", side_effect=AssertionError):
                self.assertEqual(gd.choose(obs, model), len(obs.moves) - 1)
                model["weights"][0] = 1
                self.assertNotEqual(gd.choose(obs, model), len(obs.moves) - 1)

    def test_public_structure_partner_and_off_menu_demonstration(self):
        hand = parse("♠A ♥A ♣A ♦A ♠3 ♥3 ♠5 ♣8 ♦10 ♠J")
        target = Move("single", (8,), 2)
        obs = replace(deal(0, 7).observe(), seat=0, hand=hand, counts=(10, 2, 3, 13),
                      leader=2, target=target, moves=legal(hand, 7, target))
        self.assertEqual(stage.name(obs), "middle")
        self.assertEqual(stage.name(replace(obs, hand=hand[:9])), "endgame")
        self.assertEqual(stage.name(replace(obs, hand=(hand * 2)[:18])), "middle")
        self.assertEqual(stage.name(replace(obs, hand=(hand * 2)[:19])), "opening")
        options, vectors = stage.menu(obs, policy.choose)
        self.assertEqual(obs.moves[options[0]], PASS)
        self.assertLessEqual(len(options), 5)
        rows = [dict(zip(rerank.FEATURES, x, strict=True)) for x in vectors[1:]]
        self.assertTrue(all(x["pass_friendly"] == x["pass_urgent"] == -1 for x in rows))
        self.assertTrue(any(x["bomb"] and x["bomb_left"] == -1 for x in rows))
        self.assertTrue(any(x["groups_left"] and not x["bomb"] for x in rows))
        self.assertTrue(any(not x["bomb_left"] and not x["groups_left"] for x in rows))
        shown = next(i for i in range(len(obs.moves)) if i not in options)
        same, expanded = stage.menu(obs, policy.choose, shown)
        self.assertEqual((same, expanded[:-1]), (options, vectors))
        self.assertEqual(len(expanded[-1]), len(rerank.FEATURES))

    def test_critical_prefers_style_disagreement_to_random_position(self):
        zero = tuple(self.parent["weights"])
        proxy = dict(self.parent, schema=gd.phased_schema(self.parent["schema"]), weights=list(zero) * 3)
        proxy["weights"][1] = 1.
        other = (1., -1., *zero[2:])
        different = (1., 1., *zero[2:])
        agree = gd._Window(None, "opening", (0, 1), (zero, other), 0)
        disagree = gd._Window(None, "opening", (0, 1, 2), (zero, other, different), 0)
        self.assertEqual(gd._critical([agree, disagree], proxy, Random(0)), (disagree, 2, None))
        tactical = list(other)
        tactical[rerank.FEATURES.index("pass_friendly")] = 1
        partner = agree._replace(vectors=(zero, tuple(tactical)))
        self.assertEqual(gd._critical([agree, partner], proxy, Random(0)), (partner, 1, None))

    def test_closed_json_and_validation(self):
        models, stats, proxy = self.trained
        for model in [self.parent, *models, proxy]:
            gd.validate(json.loads(json.dumps(model, allow_nan=False)))
            self.assertEqual(set(model), {"rules", "schema", "weights"})
            self.assertEqual(len(model["weights"]), (1 if model is self.parent else 3) * len(rerank.FEATURES))
        for model in [*models, proxy]:
            self.assertEqual(model["schema"], gd.phased_schema(self.parent["schema"]))
            self.assertNotEqual(model["schema"], self.parent["schema"])
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        for bad in (None, {}, [], dict(self.parent, seed=1), dict(self.parent, rules="other"),
                    dict(self.parent, schema=2), dict(self.parent, weights=[]),
                    dict(models[0], weights=self.parent["weights"]),
                    dict(self.parent, weights=models[0]["weights"]),
                    dict(models[0], schema="gd-phased-1:" + models[0]["schema"]),
                    dict(self.parent, weights=(0.,) * 20), dict(self.parent, schema="gd-all-stage-1:x"),
                    dict(self.parent, schema="gd-all-stage-1:" + models[0]["schema"])):
            with self.assertRaises(ValueError):
                gd.validate(bad)
        for invalid in (True, "0", None, -21, float("inf"), float("nan"), 10**400):
            bad = gd.baseline()
            bad["weights"][0] = invalid
            with self.assertRaises(ValueError):
                gd.validate(bad)
        with self.assertRaises(ValueError):
            gd.choose(deal(0), self.parent)

    def test_replay_loss_only_reproducibility_and_privacy(self):
        record = self.record
        win = dict(record, team=1 - record["team"])
        before = json.dumps([self.parent, record])
        seeds = []
        levels = []

        def referee(seed, level):
            seeds.append(abs(seed))
            levels.append(level)
            return _Referee(deal(seed, level))

        with patch.object(gd, "deal", referee), patch.object(gd, "_finish", wraps=gd._finish) as finish:
            models, stats, proxy = gd.fit(self.parent, [record], 57)
        self.assertEqual(finish.call_count, stats["selfplay_positions"] + 2 * stats["external_positions"])
        self.assertEqual(Counter(levels[1:]), {level: 2 for level in range(2, 15)})
        self.assertEqual(len(set(seeds)), stats["selfplay_games"] + 1)
        self.assertTrue(all(seed >= 2**64 for seed in seeds[1:]))
        self.assertEqual(before, json.dumps([self.parent, record]))
        self.assertEqual((models, stats, proxy), gd.fit(self.parent, [record], 57))
        self.assertNotEqual(models, self.trained[0])
        self.assertNotEqual(proxy, self.trained[2])
        self.assertEqual(stats["proxy_source"], "external_losses")
        self.assertEqual(stats["external_losses"], 1)
        self.assertGreater(stats["external_pairs"], 0)
        self.assertEqual(stats["external_pairs"], stats["external_positions"])
        for phase, counts in stats["stages"].items():
            self.assertEqual(counts["external_positions"], 1)
            self.assertGreater(counts["opponent_decisions"], 0)
            self.assertGreater(counts["proxy_pairs"], 0)
            self.assertTrue(any(gd._coeff(proxy, phase)))
            self.assertLessEqual(counts["proxy_changes"], counts["selfplay_positions"] + 1)
        self.assertGreater(sum(c["proxy_changes"] for c in stats["stages"].values()), 0)
        for name in ("external_positions", "opponent_decisions", "proxy_pairs",
                     "selfplay_positions", "candidate_disagreements"):
            self.assertEqual(stats[name], sum(x[name] for x in stats["stages"].values()))
        for k in (0, 1):
            self.assertEqual(stats["candidate_changes"][k],
                             sum(x["candidate_changes"][k] for x in stats["stages"].values()))
        self.assertGreater(stats["proxy_pairs"], 0)
        self.assertGreater(stats["opponent_decisions"], stats["divergences"]["agree"])
        self.assertEqual(stats["selfplay_pairs"], self.trained[1]["selfplay_pairs"])
        self.assertFalse({"seed", "moves", "hand", "team", "level", "history"} & stats.keys())
        self.assertEqual(gd.fit(self.parent, [win], 57),
                         (self.trained[0], dict(self.trained[1], external_games=1), self.trained[2]))

    def test_fit_again_from_promoted_json(self):
        previous = self.trained[0][0]
        parent = json.loads(json.dumps(previous))
        models, stats, proxy = gd.fit(parent, [self.record], 135)
        self.assertEqual(previous, parent)
        self.assertNotIn(parent, models)
        self.assertTrue(models)
        for meta in stats["calibration"]:
            self.assertGreater(sum(meta["changes"].values()), 0)
            for phase, n in meta["changes"].items():
                self.assertLessEqual(100 * n, meta["cap_percent"] * stats["stages"][phase]["calibration_positions"])
        for model in [*models, proxy]:
            gd.validate(model)
            self.assertEqual(model["schema"], parent["schema"])

    def test_no_signal_does_not_manufacture_changes(self):
        zero = tuple(self.parent["weights"])
        rows = {phase: [((1., 1., *zero[2:]), 0, 0)] for phase in stage.NAMES}
        self.assertEqual(gd._proposals(self.parent, rows, self.calibration, {"v2_score"}), ([], []))
        ties = [((zero, (1., 1., *zero[2:])), 0)] * 200
        self.assertEqual(gd._calibrate(zero, [1., *zero[1:]], ties, 2), list(zero))

    def test_focus_recalibrated_after_feature_mask(self):
        models, stats, _ = gd.fit(self.parent, [], 57, scope={"v2_score", "power", "bomb", "wild"})
        focused = [(m, c) for m, c in zip(models, stats["calibration"], strict=True)
                   if c["objective"] == "focused"]
        self.assertEqual(len(focused), 1)
        model, meta = focused[0]
        for phase, menus in self.calibration.items():
            weights = gd._coeff(model, phase)
            n = sum(gd._pick(weights, xs) != old for xs, old in menus)
            self.assertLessEqual(n * 100, len(menus))
            self.assertEqual(n, meta["changes"][phase])
            for k, w in zip(rerank.FEATURES, weights, strict=True):
                if k not in {"alternative", "v2_score", "power", "bomb", "wild"}:
                    self.assertEqual(w, 0.)

    def test_nonzero_incumbent_cannot_be_wiped_out(self):
        zero = tuple(self.parent["weights"])
        prior = [1., *zero[1:]]
        menus = [((zero, (1., .1, *zero[2:])), 1)] * 200
        self.assertEqual(gd._calibrate(prior, [-1., *zero[1:]], menus, 1), prior)

    def test_development_no_collapse_on_bounded_v5_losses(self):
        # Synthetic fixture from the original all-stage failure. The opponents,
        # training and development deals are independent of the production ledger.
        parent = gd.challenger(bounded=True)
        losses = []
        for k in range(5):
            seed, level, team = 0x475430520000 + k, 2 + k, 1 - k % 2
            s, moves = deal(seed, level), []
            while s.turn is not None:
                obs = s.observe()
                move = gd.choose(obs, parent) if s.turn % 2 == team else gd_native.BASES[gd_native.V10](obs)
                moves.append(move)
                s = s.play(move)
            self.assertLess(s.scores[team], 0)
            losses.append(dict(seed=seed, level=level, team=team, moves=moves))
        models, stats, _ = gd.fit(parent, losses, 117157013372848324528996249173315310302,
                                  scope=gd_cycle.FOCUS["value"])
        self.assertEqual(stats["external_losses"], 5)
        self.assertEqual([c["objective"] for c in stats["calibration"]], ["net", "net_win", "focused"])
        draws = [(0x514147440000 + i, 2 + i) for i in range(13)]
        for model in models:
            result = gd_gate.evaluate(model, parent, parent, draws)
            self.assertGreater(result["delta_net"]["mean"], -1.)

    def test_training_worlds_preserve_observation_and_pass_count(self):
        rng = Random(6)
        passed = False
        for w in self.windows:
            obs = w.state.observe()
            root = gd._resample(obs, rng)
            self.assertEqual(root.observe(), obs)
            self.assertEqual(root.passes, w.state.passes)
            self.assertEqual(root.order, w.state.order)
            self.assertEqual(Counter(c for h in root.hands for c in h),
                             Counter(c for h in w.state.hands for c in h))
            passed |= bool(root.passes)
        self.assertTrue(passed)
        with self.assertRaises(ValueError):
            gd._resample(replace(obs, resisted=True), rng)

    def test_same_allocation_for_both_branches_and_one_averaged_label(self):
        w = self.windows[0]
        i = gd._alternatives(w)[0]
        with patch.object(gd, "_finish", side_effect=[-1, 1, 2, 1, -2, -3]) as finish:
            _, net, win = gd._label(w, i, None, self.parent, self.parent, Random(23))
        self.assertEqual((net, win), (0., 1/3))
        self.assertEqual(finish.call_count, 6)
        for a, b in zip(finish.call_args_list[::2], finish.call_args_list[1::2], strict=True):
            for seat in range(4):
                if seat != w.state.turn:
                    self.assertEqual(a.args[0].hands[seat], b.args[0].hands[seat])

    def test_invalid_or_unfinished_replay_rejected(self):
        r = self.record
        for bad in (None, {}, dict(r, team=True), dict(r, team=2), dict(r, seed="1"),
                    dict(r, level=15), dict(r, research=False), dict(r, training=False),
                    dict(r, moves=r["moves"][:-1]), dict(r, moves=r["moves"] + [0]),
                    dict(r, moves=[False]), dict(r, moves=[-1])):
            with self.assertRaises(ValueError):
                gd.fit(self.parent, [bad], 1)


if __name__ == "__main__":
    unittest.main()
