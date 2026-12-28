"""Isolated DDZ54 checks. All games are synthetic and generated locally."""
from collections import Counter
from dataclasses import replace
import json
from random import Random
import unittest
from unittest.mock import patch

from engines.doudizhu import compact, endplay, player, proof, worlds
from evolution import ddz_policy as ddz
from projects.doudizhu.rules import DECK, VERSION, deal, settle


def _record(seed, seat):
    state, moves = deal(seed), []
    while state.turn is not None:
        view = state.actor()
        moves.append(player.choose(view, "v1") if view.seat == seat else endplay.choose(view))
        state = state.step(moves[-1])
    return dict(seed=seed, seat=seat, moves=moves), state


def _real_positions():
    # 344833 has a non-finishing forced win inside a partial 550-node proof.
    for i in (*range(12), 33):
        state = deal(344800 + i)
        while state.turn is not None:
            view = state.actor()
            index = endplay.choose(view)
            yield state, view, index
            state = state.step(index)


class ViewTests(unittest.TestCase):
    def test_native_scores_rankings_and_protected_turns(self):
        parent = ddz.baseline()
        override = dict(parent, weights=[20., *ddz._ZERO[1:]] * len(ddz.STAGES))
        seen, groups = set(), set()
        for _, v, expected in _real_positions():
            ranked = ddz._ranked(v)
            groups.add(ddz._stage(v))
            self.assertIs(type(ddz.choose(v, parent)), int)
            self.assertEqual(ddz.choose(v, parent), expected)
            self.assertEqual(ddz.choose(v, ddz.anchor()), player.choose(v, "v1"))
            self.assertEqual(ranked[0], (expected, 0.))
            if len(v.actions) == 1:
                seen.add("forced")
            elif any(len(m.cards) == len(v.hand) for m in v.actions):
                seen.add("out")
            elif sum(v.counts) <= 13:
                cert = proof.try_solve(v)
                if sum(v.counts) > 8 and cert.winners:
                    seen.add("proof")
                if (result := endplay.bounded(v)) and result["closed"]:
                    seen.add("closed")
            else:
                values, _ = compact.scores(v)
                scale = 1 if v.landlord is None else ddz._PLAY_GAP
                order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
                close = [(i, round((values[i] - values[expected]) / scale, 7))
                         for i in order[:4] if values[expected] - values[i] <= scale]
                self.assertEqual(ranked, tuple(close))
                self.assertEqual(ddz.choose(v, override), ranked[int(len(ranked) > 1)][0])
                if v.landlord is not None:
                    for a, b in zip(ddz._predict(v), values, strict=True):
                        self.assertAlmostEqual(a, b, places=9)
                continue
            self.assertEqual(len(ranked), 1)
            self.assertEqual(ddz.choose(v, override), expected)
        self.assertEqual(seen, {"forced", "out", "proof", "closed"})
        self.assertEqual(groups, set(ddz.STAGES))

    def test_bid_hidden_bottom_previous_bidder_and_all_pass(self):
        start = deal(880)
        rng = Random(101)
        for state in (start, start.step(1), start.step(1).step(1), start.step(0).step(0)):
            v = state.actor()
            roots = [ddz._resample(v, rng) for _ in range(8)]
            self.assertGreater(len({s.bottom for s in roots}), 1)
            for root in roots:
                self.assertEqual(v.bottom, ())
                self.assertEqual(root.actor(), v)
                self.assertEqual(root.bidder, state.bidder)
                self.assertCountEqual(sum(root.hands, ()) + root.bottom, DECK)
                if len(v.history) == 2:
                    after = root.step(0)
                    self.assertEqual(after.landlord, state.bidder)
                    if state.bidder is None:
                        self.assertIsNone(after.turn)
                    else:
                        self.assertEqual(after.actor().bottom, root.bottom)
                        self.assertEqual(len(after.actor().hand), 20)
        with self.assertRaises(ValueError):
            ddz._resample(replace(start.actor(), bottom=start.bottom), rng)

    def test_farmer_reserves_only_unplayed_landlord_bottom(self):
        rng = Random(11)
        seen = set()
        for state, v, _ in _real_positions():
            if v.landlord is None:
                continue
            root = ddz._resample(v, rng)
            self.assertEqual(root.actor(), v)
            self.assertEqual(root.bottom, v.bottom)
            self.assertEqual(root.hands[v.seat], v.hand)
            self.assertCountEqual(sum(root.hands, ()), sum(state.hands, ()))
            played = Counter(c for seat, m in v.history if seat == v.landlord for c in m.cards)
            reserved = Counter(v.bottom) - played
            self.assertLessEqual(reserved, Counter(root.hands[v.landlord]))
            if v.seat != v.landlord:
                if sum(reserved.values()) == 3:
                    seen.add("full")
                if 0 < sum(reserved.values()) < 3:
                    seen.add("partial")
                if not reserved:
                    seen.add("spent")
                if len(set(v.bottom)) < 3:
                    seen.add("repeated")
                if sum(v.counts) <= 8:
                    states, _ = worlds.worlds(v)
                    self.assertIn(root, states.values())
                    seen.add("enumerated")
            if state.hands != root.hands:
                seen.add("new")
        self.assertEqual(seen, {"full", "partial", "spent", "repeated", "enumerated", "new"})

    def test_closed_json_and_bad_inputs(self):
        model = ddz.baseline()
        self.assertEqual(model["rules"], VERSION)
        for item in (None, {}, [], dict(model, rules="GD108-v1"), dict(model, schema=[]),
                     dict(model, schema="unknown"), dict(model, seed=1), dict(model, weights=[]),
                     dict(model, weights=tuple(model["weights"])), dict(ddz.anchor(), weights=[1.])):
            with self.assertRaises(ValueError):
                ddz.validate(item)
        for invalid in (True, "0", None, -21, float("inf"), float("nan"), 10**400):
            bad = ddz.baseline()
            bad["weights"][0] = invalid
            with self.assertRaises(ValueError):
                ddz.validate(bad)
        for invalid in (deal(10), None, replace(deal(10).actor(), actions=())):
            with self.assertRaises(ValueError):
                ddz.choose(invalid, model)
        for scope in (set(), [], "arbitrary", 2):
            with self.assertRaises(ValueError):
                ddz.fit(model, [], 0, scope=scope)
        with self.assertRaises(ValueError):
            ddz.fit(ddz.anchor(), [], 0)
        with self.assertRaises(ValueError):
            ddz.fit(model, [], False)

    def test_ineligible_and_malformed_replays(self):
        r, _ = _record(1326103, 0)
        for bad in (None, {}, dict(r, seat=True), dict(r, seat=3), dict(r, seed="1"),
                    dict(r, research=True), dict(r, moves=r["moves"][:-1]), dict(r, moves=[False]),
                    dict(r, moves=r["moves"] + [0]), dict(r, moves=[-1]), dict(r, moves=tuple(r["moves"]))):
            with self.assertRaises(ValueError):
                ddz.fit(ddz.baseline(), [bad], 1)
        self.assertFalse(ddz._replay(dict(r, seat=1)))
        self.assertFalse(ddz._replay(dict(seed=87, seat=2, moves=[0, 0, 0])))
        # Seat 0 is the winning external farmer. Its partner 2 finished first.
        self.assertEqual({state.turn for state, _ in ddz._replay(r)}, {0, 1})

    def test_without_numpy_uses_release_math(self):
        state = deal(173).step(3)
        v = state.actor()
        ranked = ddz._ranked(v)
        with patch.object(ddz, "np", None):
            self.assertEqual(ddz._ranked(v), ranked)
            self.assertEqual(ddz._predict(v), compact.predict(v))
            self.assertEqual(ddz.choose(v, ddz.baseline()), endplay.choose(v))


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = ddz.baseline()
        fixtures = [_record(seed, seat) for seed, seat in (
            (1326103, 0), (1326136, 0), (1326114, 2), (1326115, 0), (1326104, 1))]
        cls.examples = [r for r, _ in fixtures] + [dict(seed=87, seat=2, moves=[0, 0, 0])]
        cls.losses = [(r, s) for r, s in fixtures if settle(s)["scores"][r["seat"]] > 0]
        cls.before = json.dumps([cls.parent, cls.examples])
        cls.windows = []
        cls.draws = []
        label = ddz._label
        propose = ddz._proposals

        def capture(w, *args, **kwargs):
            cls.windows.append((w, kwargs.get("external")))
            return label(w, *args, **kwargs)

        def proposals(parent, rows, calibration, scope):
            cls.rows, cls.calibration = rows, calibration
            return propose(parent, rows, calibration, scope)

        def draw(number):
            cls.draws.append(number)
            return deal(number)

        with patch.object(ddz, "_label", capture), patch.object(ddz, "_proposals", proposals), \
                patch.object(ddz, "deal", draw):
            cls.models, cls.stats, cls.proxy = ddz.fit(cls.parent, cls.examples, 57, scope="value")

    def test_external_winners_and_only_hostile_platform_seats(self):
        stats = self.stats
        self.assertEqual((stats["external_games"], stats["external_losses"]), (6, 4))
        self.assertEqual(stats["external_losses"], len(self.losses))
        self.assertEqual(stats["proxy_source"], "external_losses")
        self.assertGreater(stats["proxy_pairs"], 0)
        self.assertEqual(stats["opponent_decisions"], sum(stats["divergences"].values()))
        self.assertGreater(stats["external_positions"], 0)
        self.assertEqual(stats["external_positions"], stats["external_pairs"])
        self.assertLessEqual(stats["external_positions"], 4 * len(self.losses))
        seen = set()
        for w, external in self.windows:
            if external is None:
                continue
            matches = [s for r, s in self.losses if r["seat"] == external
                       and s.history[:len(w.state.history)] == w.state.history
                       and s.bottom == w.state.bottom]
            self.assertEqual(len(matches), 1)
            self.assertLess(settle(matches[0])["scores"][w.state.turn], 0)
            self.assertNotEqual(w.state.turn, external)
            seen.add(w.stage.split("_")[0])
        self.assertEqual(seen, {"bid", "landlord", "farmer"})
        self.assertEqual(self.before, json.dumps([self.parent, self.examples]))
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        for key in ("external_positions", "selfplay_positions", "proxy_pairs", "opponent_decisions"):
            self.assertEqual(stats[key], sum(c[key] for c in stats["stages"].values()))
        self.assertEqual(stats["label_worlds"], 3)
        self.assertEqual(stats["selfplay_games"], 52)
        self.assertLessEqual(stats["selfplay_positions"], 7 * stats["selfplay_games"])
        self.assertEqual(stats["selfplay_pairs"], stats["selfplay_positions"])
        self.assertEqual(len(self.draws), stats["selfplay_games"] + len(self.examples))
        self.assertEqual(len(set(map(abs, self.draws))), len(self.draws))
        self.assertTrue(all(x >= 2**64 for x in self.draws[len(self.examples):]))

    def test_seat_specific_proxy_and_common_random_worlds(self):
        w = next(w for w, ext in self.windows if ext is not None and w.stage != "bid")
        j = int(w.chosen == 0)
        with patch.object(ddz, "_finish", side_effect=[-1, 1, 2, 1, -2, -3]) as finish:
            _, net, win = ddz._label(w, j, self.parent, Random(23), external=0, proxy=self.proxy)
        self.assertEqual((net, win), (0., 1/3))
        self.assertEqual(finish.call_count, 6)
        for a, b in zip(finish.call_args_list[::2], finish.call_args_list[1::2], strict=True):
            self.assertEqual(a.args[0].bottom, b.args[0].bottom)
            for seat in range(3):
                if seat != w.state.turn:
                    self.assertEqual(a.args[0].hands[seat], b.args[0].hands[seat])
        with patch.object(ddz, "_choose", wraps=ddz._choose) as choose:
            ddz._finish(deal(1326103), 1, self.parent, 0, self.proxy)
        self.assertEqual({call.args[0].seat for call in choose.call_args_list}, {0, 1, 2})
        for call in choose.call_args_list:
            v, model = call.args
            self.assertIs(model, self.proxy if v.seat == 0 else self.parent)

    def test_bid_pairs_keep_same_bottom_and_score_draws(self):
        w = next(w for w, _ in self.windows if w.stage == "bid")
        with patch.object(ddz, "_finish", side_effect=[0, 48, 24, 16, -48, 0]) as finish:
            _, net, win = ddz._label(w, int(w.chosen == 0), self.parent, Random(18))
        self.assertEqual((net, win), (8., 1/3))
        bottoms = [c.args[0].bottom for c in finish.call_args_list]
        self.assertEqual(bottoms[::2], bottoms[1::2])
        self.assertGreater(len(set(bottoms)), 1)
        override = ddz.baseline()
        override["weights"][0] = 1.
        self.assertNotEqual(ddz.choose(w.state.actor(), override), w.options[w.chosen])
        other = next(w for w, _ in self.windows if w.stage != "bid")
        self.assertEqual(ddz.choose(other.state.actor(), override), other.options[other.chosen])

    def test_group_caps_focus_and_actual_decisions(self):
        self.assertEqual(set(self.stats["stages"]), set(ddz.STAGES))
        self.assertEqual([m["objective"] for m in self.stats["calibration"]], ["net", "net_win", "focused"])
        for model in [*self.models, self.proxy, self.parent, ddz.anchor()]:
            ddz.validate(json.loads(json.dumps(model, allow_nan=False)))
        for i, (m, meta) in enumerate(zip(self.models, self.stats["calibration"], strict=True)):
            self.assertGreater(sum(meta["changes"].values()), 0)
            for stage, menus in self.calibration.items():
                counts = self.stats["stages"][stage]
                self.assertEqual(counts["calibration_positions"], len(menus))
                self.assertGreater(counts["selfplay_positions"], 0)
                weights = ddz._coeff(m, stage)
                changed = sum(ddz._pick(weights, xs) != old for xs, old in menus)
                self.assertEqual(meta["changes"][stage], changed)
                self.assertLessEqual(100 * changed, meta["cap_percent"] * len(menus))
                self.assertLessEqual(meta["cap_percent"], 2)
                if meta["objective"] == "focused":
                    for key, weight in zip(ddz.FEATURES, weights, strict=True):
                        if key not in ddz.FOCUS["value"] | {"alternative"}:
                            self.assertEqual(weight, 0.)
            changes = Counter()
            for w, _ in self.windows:
                expected = w.options[w.chosen]
                v = w.state.actor()
                self.assertEqual(ddz.choose(v, self.parent), expected)
                pick = ddz.choose(v, m)
                self.assertIn(pick, w.options)
                changes[w.stage] += pick != expected
            for stage, counts in self.stats["stages"].items():
                self.assertEqual(changes[stage], counts["candidate_changes"][i])
            self.assertEqual(sum(changes.values()), self.stats["candidate_changes"][i])

    def test_scope_zero_signal_and_nonzero_retraining(self):
        empty = {s: [((1., *ddz._ZERO[1:]), 0., 0.)] for s in ddz.STAGES}
        for scope in (None, *ddz.FOCUS):
            self.assertEqual(ddz._proposals(self.parent, empty, self.calibration, scope), ([], []))
        prior = [1., *ddz._ZERO[1:]]
        tied = [((ddz._ZERO, tuple(prior)), 1)] * 200
        self.assertEqual(ddz._calibrate(prior, [-1., *ddz._ZERO[1:]], tied, 1), prior)
        previous = json.loads(json.dumps(self.models[0]))
        with patch.object(ddz, "_SELFPLAY", 3):
            new = ddz.fit(previous, [], 135, scope="guard")
            self.assertEqual(new, ddz.fit(previous, [], 135, scope="guard"))
        self.assertEqual(previous, self.models[0])
        self.assertNotIn(previous, new[0])
        self.assertEqual(new[1]["external_games"], 0)
        self.assertEqual(new[2], ddz.anchor())

    def test_no_severe_regression_on_independent_rotated_deals(self):
        # Each deal contributes three paired actor scores. An all-parent table
        # has zero total, so the rotated candidate sum equals its paired delta.
        self.assertTrue(self.models)
        for model in self.models:
            net, wins = [], []
            for i in range(13):
                seed = 0x514144440000 + i
                ref = deal(seed)
                while ref.turn is not None:
                    ref = ref.step(ddz.choose(ref.actor(), self.parent))
                base = settle(ref)["scores"]
                for seat in range(3):
                    state = deal(seed)
                    while state.turn is not None:
                        policy = model if state.turn == seat else self.parent
                        state = state.step(ddz.choose(state.actor(), policy))
                    score = settle(state)["scores"][seat]
                    net.append(score - base[seat])
                    wins.append(int(score > 0) - int(base[seat] > 0))
            self.assertGreater(sum(net) / len(net), -1.)
            self.assertGreater(sum(wins) / len(wins), -.20)


if __name__ == "__main__":
    unittest.main()
