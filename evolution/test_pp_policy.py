"""Native PP45 policy, paired labeling and calibration invariants."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from . import RULES, league, policies, pp_policy as policy, pp_train, store
from pp45.belief import sample_hands
from pp45.engine import State, deal, parse
from pp45.player import View


def phased(base="deep"):
    head = dict(base=base, **{s: list(policy.ZERO) for s in policy.STAGES})
    return dict(policies.BASE, phased=head)


def favor_power():
    w = list(policy.ZERO)
    w[:2] = [-policy.MIN_COST, policy.MIN_GAP_WEIGHT]
    w[policy.FEATURES.index("power")] = 1.
    return w


class PolicyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        policies.prepare()

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))

    def test_search_choice_is_first_and_development_cache_isolation(self):
        # Frozen V12 root prefers 77. Its actual search plays 33.
        view = View.from_state(deal(503))
        with policies.NATIVE:
            native = policy.native(view, policies.components()[0])
            chosen = policies.base_action(view, None)
        ids, xs = policy.menu(view, chosen, native)
        self.assertEqual([view.actions[i].cards for i in ids], [(3, 3), (7, 7)])
        self.assertEqual(policy.pick(policy.ZERO, xs), 0)
        self.assertEqual(policy.menu(view, 0, native), ((0,), (policy.ZERO,)))
        spec = phased()
        spec["phased"]["middle"] = favor_power()
        neutral = policies.register(self.home, spec)
        self.assertEqual(policies.player(self.home, neutral)(view), chosen)
        spec["phased"]["opening"] = favor_power()
        key = policies.register(self.home, spec)
        data = store.read(self.home / "models" / f"{key}.json")
        actor = policies.make_player(key, policies.validate_snapshot(data, key))
        data["spec"]["phased"]["opening"] = list(policy.ZERO)
        self.assertEqual(actor(view), ids[1])
        for versions in (("deep", key), (key, "deep")):
            cache = {}
            results = {v: league._development(self.home, v, view, cache) for v in versions}
            self.assertEqual(results, {"deep": chosen, key: ids[1]})
        with self.assertRaises(ValueError):
            actor(deal(503))

    def test_forced_finish_one_card_and_clear_root_are_protected(self):
        root = Mock()
        for hand, enemy in (("3333", "567"), ("33445", "8"), ("4", "567")):
            view = View.from_state(State((parse(hand), parse(enemy))))
            self.assertFalse(policy.native(view, root))
        root.infer.assert_not_called()
        with policies.NATIVE:
            self.assertFalse(policy.native(View.from_state(deal(500)), policies.components()[0]))
        for n, stage in [(15, "opening"), (11, "opening"), (10, "middle"),
                         (6, "middle"), (5, "endgame"), (2, "endgame")]:
            self.assertEqual(policy.stage(View.from_state(State((deal(501).hands[0][:n], (4, 5))))), stage)

    def test_native_worlds_paired_and_history_compatible(self):
        state = deal(1285)
        for i in [17, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0]:
            view = View.from_state(state)
            with policies.NATIVE:
                scores = policy.native(view, policies.components()[0])
            if scores and view.seat == 0 and policy.stage(view) == "middle":
                break
            state = state.play(view.actions[i])
        else:
            self.fail("missing native middle-game menu")
        ids, xs = policy.menu(view, next(iter(scores)), scores)
        with patch.object(policies, "rollout", wraps=policies.rollout) as evaluate:
            pairs = pp_train._label(view, ids, xs, 1)
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.args[:2], (view, ids))
        hands = evaluate.call_args.args[2]
        self.assertEqual(hands, sample_hands(view.hand, view.opp_n, view.history, view.seat, pp_train.WORLDS))
        with policies.NATIVE:
            scores = policies.rollout(view, ids, hands)
        self.assertEqual(len(pairs), len(ids) - 1)
        for (x, net, win), i in zip(pairs, [i for i in range(len(ids)) if i != 1], strict=True):
            np.testing.assert_allclose(x, np.subtract(xs[i], xs[1]))
            self.assertEqual(net, (scores[i, 0] - scores[1, 0]).mean())
            self.assertEqual(win, (scores[i, 1] - scores[1, 1]).mean() / 2)
        with patch.object(pp_train, "sample_hands", return_value=()):
            self.assertEqual(pp_train._label(view, ids, xs, 0), [])

    def test_calibration_counts_reversions_and_never_forces_an_override(self):
        prior = list(policy.ZERO)
        menus = []
        for i in range(100):
            x = list(policy.ZERO)
            x[0], x[policy.FEATURES.index("power")] = 1., i / 100
            menus.append(((policy.ZERO, x), 0))
        fitted = pp_train._calibrate(prior, favor_power(), menus, 2)
        self.assertEqual(sum(policy.pick(fitted, xs) for xs, _ in menus), 2)
        self.assertEqual(pp_train._calibrate(prior, favor_power(), menus[:40], 2), prior)
        self.assertEqual(pp_train._fit_stage(prior, [(x, 0., 0.)], menus, 3., 10., 2), prior)
        active = [(xs, policy.pick(fitted, xs)) for xs, _ in menus]
        changed = pp_train._calibrate(fitted, favor_power(), active, 1)
        self.assertLessEqual(sum(policy.pick(changed, xs) != j for xs, j in active), 1)
        self.assertEqual(pp_train._fit_stage(fitted, [], active, 0., 20., 1), fitted)

    def test_legacy_identity_and_strict_snapshot_validation(self):
        spec = dict(policies.BASE, guard=.12, pilot=128, posterior=[.94]+[0.]*24)
        key = policies.register(self.home, spec, legacy=True)
        # Captured from the pre-phased source, including its original engine identifier.
        self.assertEqual(key, "cc6f5485f02f21c4713b902c5bce9cfd099481a2e61c95c1deda185cda59a974")
        before = policies.player(self.home, key)
        zero = policies.make_player("new", dict(spec, phased=phased("late")["phased"]))
        state = deal(781100000103)
        for i in [18, 0, 9, 0, 0, 8, 0, 0, 0]:
            state = state.play(state.actions()[i])
        view = View.from_state(state)
        self.assertEqual((before(view), zero(view)), (7, 7))
        self.assertNotEqual(policies.legacy_engine_id(), policies.engine_id())
        current = dict(schema=2, rules=RULES, engine=policies.engine_id(), spec=phased())
        for wrong in [dict(current, engine=policies.LEGACY_ENGINE), dict(current, schema=1),
                      dict(current, engine="a"*64), dict(current, rules="wrong"),
                      dict(current, schema=True, spec=spec), dict(current, additional=0)]:
            with self.assertRaises(ValueError):
                policies.validate_snapshot(wrong, store.digest(wrong))
        with self.assertRaises(ValueError):
            policies.validate_snapshot(current, store.digest(current), legacy=True)
        with self.assertRaises(ValueError):
            policies.register(self.home, phased(), legacy=True)
        for bad in ([0.], [True] * len(policy.ZERO), [float("nan")] * len(policy.ZERO),
                    [22.] * len(policy.ZERO), [1.] * len(policy.ZERO)):
            invalid = deepcopy(current["spec"])
            invalid["phased"]["middle"] = bad
            with self.assertRaises(ValueError):
                policies.register(self.home, invalid)
