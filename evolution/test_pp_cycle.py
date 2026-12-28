"""Isolated PP45 round, consent and cross-engine regression checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import arena, bot, cycle, league, policies, pp_train, runtime, store, train, verify
from .test_pp_policy import favor_power, phased
from pp45.engine import deal


class PhasedRoundTests(TestCase):
    @classmethod
    def setUpClass(cls):
        policies.prepare()

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))

    def test_real_double_consent_event_reaches_only_the_platform_seat(self):
        a = arena.Arena(self.home)
        token = a.register(dict(name="test", version="bot", research=True, training=True))["token"]
        mid = a.request("POST", "challenges", token, dict(idempotency_key="match"))["id"]
        with (patch.object(arena.secrets, "choice", return_value=(1, deal(1285).turn)),
              patch.object(arena.secrets, "randbits", return_value=1285)):
            a.request("POST", f"challenges/{mid}/accept", token)
        path = f"matches/{mid}"
        while (turn := a.request("GET", path, token))["type"] == "turn":
            a.request("POST", path + "/actions", token,
                      dict(turn_id=turn["turn_id"], revision=turn["revision"], index=bot.choose(turn)))
        self.assertEqual(turn["status"], "complete")
        row, = runtime.examples(self.home)
        self.assertEqual((row["seat"], row["net"], row["win"]), (0, -turn["net"], not turn["win"]))
        # Newer research-only matches cannot crowd the licensed match out.
        for seed in range(10, 17):
            game = league.game(self.home, seed, ("pure", "pure"), 0, {})
            runtime.observe(self.home, dict(row, id=f"r{seed}", training=False, seed=seed,
                                            moves=game["steps"], win=game["winner"] == 0, net=game["score"]))
        external = cycle._incoming(self.home, [], 64)
        self.assertEqual(external, [row])
        self.assertEqual(cycle._incoming(self.home, [dict(external=[mid])], 64), [])
        with patch.object(pp_train, "_label", wraps=pp_train._label) as label:
            _, stats = pp_train.fit(policies.BASE, [], external, deep=True)
        self.assertEqual(stats["external_games"], 1)
        self.assertEqual(stats["stages"]["middle"]["external_positions"], 1)
        self.assertGreater(stats["stages"]["middle"]["training_pairs"], 0)
        self.assertEqual({call.args[0].seat for call in label.call_args_list}, {0})
        for change in [dict(training=False), dict(research=False), dict(practice=True),
                       dict(status="timeout"), dict(seat=True), dict(moves=row["moves"][:-1]),
                       dict(net=row["net"] + 1)]:
            with self.assertRaises(ValueError):
                pp_train.fit(policies.BASE, [], [dict(row, **change)], deep=True)
        a.request("POST", "settings", token, dict(training=False))
        self.assertEqual(cycle._incoming(self.home, [], 64), [])

    def test_promoted_parent_retains_weights_and_search_ablation(self):
        spec = phased()
        spec["phased"]["opening"] = favor_power()
        parent = policies.register(self.home, spec)
        rows = [dict(seed=i, game=league.game(self.home, i, ("pure", "pure"), 0, {}))
                for i in range(7350, 7382)]
        recipe = train.propose(None, None, spec)
        result = train.train(self.home, rows, [], parent, recipe)
        for key in (*cycle.ORIGINAL, "shuffle"):
            new = policies.config(self.home, result["versions"][key])
            self.assertEqual(new["phased"], dict(spec["phased"], base="late"))
        self.assertEqual(policies.config(self.home, parent), spec)
        for name, audit in result["phased"]["calibration"].items():
            self.assertEqual(name in result["versions"], audit["accepted"])
            for stage, changes in audit["changes"].items():
                count = result["phased"]["stages"][stage]["calibration_positions"]
                self.assertLessEqual(changes, count * audit["cap_percent"] // 100)
        for stage in ("opening", "middle", "endgame"):
            self.assertGreater(result["phased"]["stages"][stage]["selfplay_positions"], 0)
        with self.assertRaises(InterruptedError):
            pp_train.fit(spec, rows, [], check_stop=lambda: league.check_stop(self.home, 0))

    def test_formal_selection_and_placebo_exclusion(self):
        names = (*cycle.ORIGINAL, "phase_win", "shuffle")
        versions = {k: k for k in names}
        weighted = {k: dict(delta_net={"mean": i}, delta_win={"mean": 0.}) for i, k in enumerate(names)}
        dev = dict(weighted=weighted, arms={k: dict(deep=v) for k, v in weighted.items()})
        self.assertEqual(cycle.select(dev, versions)["name"], "phase_win")
        self.assertEqual(cycle.select(dev, versions, ["phase_win"])["name"], "free")
        self.assertEqual(cycle.select(dev, versions, eligible=cycle.ORIGINAL)["name"], "free")

    def test_engine_upgrade_does_not_reset_exclusions(self):
        spec = dict(policies.BASE, pilot=128)
        old = policies.register(self.home, spec, legacy=True)
        current = policies.register(self.home, spec)
        other = policies.register(self.home, dict(spec, pilot=64))
        self.assertNotEqual(old, current)
        blocked = [old]
        cycle._exclude_aliases(self.home, {"model": current, "search": other}, blocked)
        self.assertEqual(blocked, [old, current])

    def test_resume_accepts_only_the_exact_predecessor_and_cannot_release_it(self):
        old = cycle.legacy_protocol()
        self.assertTrue(cycle.check_protocol(old))
        self.assertTrue(cycle.check_protocol(cycle.legacy_protocol(field=True), audit=True))
        self.assertFalse(cycle.check_protocol(cycle.protocol()))
        for changed in (cycle.legacy_protocol(field=True), dict(old, engine=policies.engine_id()),
                        dict(old, selection=list(cycle.ELIGIBLE)),
                        dict(old, limits=dict(old["limits"], p95_ms=999)),
                        dict(old, code=dict(old["code"], train="other"))):
            with self.assertRaises(ValueError):
                cycle.check_protocol(changed)
        folder = self.home / "rounds/000001"
        plan = dict(protocol=old, control="deep", parent="deep", opponents=["deep", "specialist"],
                    history="prior", trigger={}, auto_stage=True)
        store.seal(folder / "plan.json", plan)
        self.assertEqual(cycle._plan(self.home, folder, [], {}, 1, {}, {"rows_sha256": "prior"}, False), plan)
        with self.assertRaisesRegex(ValueError, "current release protocol"):
            verify.release(self.home, folder)
        report = dict(round=1, verdict=dict(passed=True), control="deep", selected=dict(key="x"))
        store.seal(folder / "report.json", report)
        with patch.object(verify, "release") as release:
            cycle._finish(self.home, folder, report)
            self.assertIsNone(verify.promote_latest(self.home))
            release.assert_not_called()
