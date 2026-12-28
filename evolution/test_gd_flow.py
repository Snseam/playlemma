"""Isolated GD108 end-to-end tests. No fixtures ever enter the live release ledger."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from projects.guandan.game import RULES, deal
from . import arena, gd_arena as gd, gd_bot, gd_cycle as cycle, gd_gate, gd_native, gd_policy, radar, store


class Flow(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.home = Path(tmp) / "guandan"
        self.enterContext(
            patch.dict(cycle.os.environ, {"PLAYLEMMA_GD_CHAMPION": str(self.home / "champion.json")})
        )
        self.service = gd.Arena(self.home)
        self.token = self.register()

    def register(self):
        return self.service.request(
            "POST",
            "register",
            "",
            dict(name="伙伴", version="test", public=True, research=True, training=True),
        )["token"]

    def call(self, action, **body):
        return self.service.request("POST", action, self.token, body)

    def start(self, mode="team", practice=False):
        return self.call("start", game="guandan", rules=RULES, mode=mode, practice=practice)

    def test_team_projection_replay_and_legal_moves_after_100(self):
        with patch.object(gd.secrets, "randbits", return_value=87310022):
            r = self.start()
        original = r
        other = self.register()
        with self.assertRaises(arena.Problem):
            self.service.request("POST", "state", other, dict(id=r["id"]))
        state = deal(87310022)
        longest = 0
        while r["turn"]:
            self.assertEqual(r["seats"], [0, 2])
            self.assertNotIn("seed", r)
            while state.turn not in r["seats"]:
                state = state.play(gd_policy.choose(state.observe(), gd_policy.baseline()))
            self.assertEqual(r["turn"], gd.frame(state.observe()))
            self.assertEqual(r["revision"], len(state.history))
            self.assertEqual(len(r["turn"]["hand"]), len(state.hands[state.turn]))
            longest = max(longest, r["revision"])
            move = dict(id=r["id"], index=0, revision=r["revision"])
            r = self.call("move", **move)
            state = state.play(0)
            if move["revision"] == original["revision"]:
                self.service = gd.Arena(self.home)
                self.assertEqual(r, self.call("move", **move))
                self.assertEqual(r, self.call("state", id=r["id"]))
                with self.assertRaises(arena.Problem):
                    self.call("move", **dict(move, index=1))
        self.assertGreater(longest, 100)
        self.assertEqual(r["status"], "complete")
        self.assertEqual(sorted(r["result"]["order"]), list(range(4)))
        self.assertEqual(r["result"]["net"], r["result"]["scores"][0])
        self.assertEqual(self.service.board()["board"][0]["games"], 1)
        self.assertEqual(self.start()["seats"], [1, 3])
        self.call("withdraw")
        self.assertFalse(self.service.board()["board"])

    def test_quotas_rotation_and_practice(self):
        self.service = gd.Arena(self.home, 14)
        for i in range(13):
            r = self.start("solo", True)
            self.assertEqual((r["level"], r["seats"]), (i + 2, [i % 4]))
            self.assertEqual(self.start("solo", True), r)
            self.call("resign", id=r["id"])
        self.assertFalse(self.service.board()["board"])
        r = self.start()
        self.assertEqual(r["level"], 2)
        with patch.object(gd, "time", return_value=gd.time() + 90):
            self.assertEqual(self.call("state", id=r["id"])["status"], "timeout")
        with self.assertRaises(arena.Problem) as raised:
            self.start()
        self.assertEqual(raised.exception.code, 429)
        self.assertEqual(self.service.board()["board"][0]["net"], -3)
        self.call("revoke")
        with self.assertRaises(arena.Problem):
            self.start()

    def test_http_client_through_shared_server(self):
        server = self.enterContext(arena.Server(self.home.parent))
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            client = gd_bot.Client(f"http://127.0.0.1:{server.server_port}")
            self.assertEqual(client.call("board")["rules"], RULES)
            client.token = client.call("register", dict(name="bot", version="v1"))["token"]
            with patch.object(gd_bot, "time") as clock:
                clock.monotonic.return_value = 0
                r = client.play("solo")
            self.assertEqual(r["status"], "complete")
            self.assertEqual(len(r["seats"]), 1)
            self.assertFalse(client.call("board")["board"])
        finally:
            server.shutdown()
            t.join(3)

    def test_authorized_loss_only_and_withdrawal_during_verification(self):
        with patch.object(gd.secrets, "randbits", side_effect=range(320, 400)):
            for _ in range(10):
                r = self.start()
                while r["turn"]:
                    r = self.call(
                        "move", id=r["id"], revision=r["revision"], index=gd_bot.choose(r["turn"])
                    )
                if r["result"]["win"]:
                    break
        self.assertTrue(r["result"]["win"])
        info = radar.scan(self.home, game="guandan")
        with gd.transaction(self.home) as db:
            plan = cycle._plan(db, gd.current(db), dict(reason="manual"), info)
            parent, samples = cycle._check(db, plan)
            self.assertEqual(len(samples), 1)
        models, stats, _ = cycle._train(parent, samples, plan)
        self.assertEqual(stats["external_losses"], 1)
        self.assertGreater(stats["opponent_decisions"], 0)
        self.assertTrue(set(gd_native.BASES) <= {m["schema"] for m in models})
        self.assertEqual([len(plan[k]) for k in ("dev", "spar", "a", "b")], [52, 52, 520, 520])
        self.assertEqual(len(plan["anchors"]), 1)
        self.assertEqual(plan["anchors"][0]["model"], gd_policy.challenger(True))
        schedules = [plan[k] for k in ("dev", "spar", "a", "b")] + [a["deals"] for a in plan["anchors"]]
        self.assertEqual(len({d[0] for group in schedules for d in group}), 1248)
        self.call("withdraw")
        self.assertEqual(cycle.run(self.home)["status"], "cancelled")
        self.assertEqual(self.service.board()["generation"], 0)

    def test_authorized_absolute_signal_filters_and_cooldown(self):
        with gd.transaction(self.home) as db:
            uid = db.execute("SELECT id FROM bots").fetchone()[0]
            db.execute(
                "INSERT INTO rounds VALUES(1,0,'scheduled','hold',0,0,?,NULL,NULL,NULL)",
                (json.dumps(dict(through=0)),),
            )
            for i in range(1, 42):
                seed = gd.reserve(db, "fixture", 2)
                db.execute(
                    """INSERT INTO games(id,owner,mode,status,seed,finish_seq,
                    generation,practice,net) VALUES(?,?,'team','complete',?,?,0,?,1)""",
                    (str(i), uid, seed, i, int(i == 1)),
                )
                if i == 40:
                    self.assertEqual(cycle.trigger(db, 0)["reason"], "scheduled")
            self.assertEqual(cycle.trigger(db, 0)["reason"], "absolute_loss")
            db.execute("UPDATE bots SET research=0")
            self.assertEqual(cycle.trigger(db, 0)["reason"], "scheduled")
            db.execute("UPDATE rounds SET ended=?", (gd.time(),))
            self.assertIsNone(cycle.trigger(db, 0))

    def test_late_candidate_triggers_one_new_bounded_attempt(self):
        info = radar.scan(self.home, game="guandan")
        proposal = gd_policy.challenger()
        report = dict(
            selected=store.digest(proposal),
            family=proposal["schema"],
            verdict=dict(passed=False, reasons=["A: candidate p99 exceeds 10.0 ms"]),
        )
        with gd.transaction(self.home) as db:
            first = cycle._plan(db, gd.current(db), dict(reason="scheduled"), info)
            db.execute(
                "UPDATE rounds SET status='hold',ended=?,report=? WHERE id=?",
                (gd.time(), json.dumps(report), first["id"]),
            )
            signal = cycle.trigger(db, 0)
            self.assertEqual(signal, dict(reason="timing"))
            second = cycle._plan(db, gd.current(db), signal, info)
            self.assertEqual(second["id"], 2)
            self.assertTrue(
                set(x[0] for t in ("a", "b") for x in first[t]).isdisjoint(
                    x[0] for t in ("a", "b") for x in second[t]
                )
            )
            self.assertIsNone(cycle.trigger(db, 0))
        options, _, _ = cycle._train(gd_policy.baseline(), [], second)
        self.assertNotIn(proposal, options)
        self.assertIn(gd_policy.challenger(True), options)

    def test_bounded_opening_and_legal_endings(self):
        from engines.guandan import tempo

        model = gd_policy.challenger(True)
        grouped = 0
        for level in range(2, 15):
            state = deal(72835100 + level, level)
            while state.turn is not None:
                obs = state.observe()
                choice = gd_policy.choose(obs, model)
                if len(obs.hand) > 12 and len(obs.moves) >= 24 and not obs.order:
                    self.assertEqual(choice, tempo.choose(obs))
                    grouped += 1
                state = state.play(choice)
        self.assertGreater(grouped, 60)
        options, _, _ = gd_policy.fit(model, [], 71)
        self.assertTrue(options)
        self.assertTrue(all(m["schema"] == gd_policy.phased_schema(gd_policy.BOUNDED) for m in options))

    def test_no_novel_action_records_a_hold_without_playing_the_gate(self):
        before = self.service.board()
        with patch.object(cycle, "_train", return_value=([], {}, gd_policy.baseline())), \
                patch.object(gd_gate, "evaluate", side_effect=AssertionError):
            result = cycle.run(self.home, force=True)
        self.assertEqual(result["status"], "hold")
        self.assertEqual(result["reasons"], ["no distinct candidate"])
        self.assertEqual(result["champion"], before["champion"])
        self.assertFalse(result["verified"])
        self.assertIsNone(self.service.board()["rounds"][0]["win_delta"])
        self.assertEqual(cycle.run(self.home)["status"], "idle")

    def test_multi_generation_frozen_opponents_and_no_recycling(self):
        info = radar.scan(self.home, game="guandan")
        baseline = gd_policy.baseline()
        prior = dict(baseline, schema=gd_native.V9)
        parent = dict(baseline, schema=gd_native.V10)
        with gd.transaction(self.home) as db:
            previous = store.digest(baseline)
            for generation, model in enumerate((prior, parent), 1):
                version = store.digest(model)
                db.execute("INSERT INTO models VALUES(?,?)", (version, json.dumps(model)))
                db.execute("INSERT INTO releases VALUES(?,?,?,'fixture',1,NULL)",
                           (generation, version, previous))
                previous = version
            plan = cycle._plan(db, gd.current(db), dict(reason="manual"), info)
            fixed = [a["model"] for a in plan["anchors"]]
            self.assertEqual(fixed, [baseline, gd_policy.challenger(True), prior])
            self.assertEqual([len(a["deals"]) for a in plan["anchors"]], [104] * 3)
            self.assertEqual(cycle._check(db, plan), (parent, []))
            plan["anchors"].pop()
            db.execute("UPDATE rounds SET plan=?", (json.dumps(plan),))
            with self.assertRaises(cycle.Stale):
                cycle._check(db, plan)
        with patch.object(gd_policy, "fit", return_value=([prior, parent], {}, prior)):
            options, _, _ = cycle._train(parent, [], dict(plan, focus=None))
        self.assertEqual([m["schema"] for m in options], [gd_native.V8, gd_native.V11])

    def test_synthetic_verified_release_pin_and_rollback(self):
        # Real fit, supervisor, A/B gate and artifact code, synthetic terminal scores.
        pinned = self.start()
        base = gd_policy.baseline()

        def favorable(state, teams, choose):
            score = 3 if teams[0] != base else -3 if teams[1] != base else 1
            return score, store.digest([state.hands, teams]), ([10000] * 8, [10000] * 8)

        with patch.object(gd_gate, "_play", side_effect=favorable):
            result = cycle.run(self.home, force=True)
        self.assertEqual(result["status"], "promoted")
        self.assertTrue(result["verified"])
        self.assertNotEqual(result["champion"], pinned["champion"])
        with gd.transaction(self.home, False) as db:
            report = json.loads(db.execute("SELECT report FROM rounds").fetchone()[0])
        self.assertEqual(len(report["anchors"]), 1)
        self.assertEqual(report["verdict"]["guards"], report["recheck"]["guards"])
        self.assertEqual(report["verdict"]["checks"]["pooled.delta_net"]["n"], 1040)
        self.assertEqual(result["delta"], {"net": 3.0, "win": .5})
        self.assertTrue((self.home / "rounds/1/anchor-0.json").is_file())
        self.assertEqual(self.call("state", id=pinned["id"]), pinned)
        self.assertEqual(store.read(self.home / "champion.json")["version"], result["champion"])
        self.call("resign", id=pinned["id"])
        for _ in range(2):
            with patch.object(gd_policy, "choose", return_value=-1):
                r = self.start()
                while r["turn"]:
                    r = self.call("move", id=r["id"], revision=r["revision"], index=0)
                self.assertEqual(r["champion"], result["champion"])
                self.assertEqual(r["status"], "platform_error")
        rolled = cycle.run(self.home)
        self.assertEqual(rolled["status"], "rollback")
        self.assertEqual(self.start()["champion"], pinned["champion"])
        self.assertEqual(store.read(self.home / "champion.json")["version"], pinned["champion"])
        self.assertEqual(self.service.board()["generation"], 2)


if __name__ == "__main__":
    unittest.main()
