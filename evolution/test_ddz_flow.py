"""Disposable DDZ league end-to-end and publication checks."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from . import arena, ddz_arena as ddz, ddz_bot, ddz_cycle as cycle, ddz_gate as gate
from . import ddz_policy as policy, radar, store


class Flow(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "doudizhu"
        self.service = ddz.Arena(self.home)
        self.key = self.service.request("POST", "register", "", dict(
            name="fixture", version="current", research=True, training=True))["token"]
        self.enterContext(patch.dict(os.environ, PLAYLEMMA_DDZ_CHAMPION=str(self.home / "champion.json"),
                                     PLAYLEMMA_DDZ_WORKERS="1"))

    def act(self, action, **kw):
        return self.service.request("POST", action, self.key, kw)

    def start(self, practice=False):
        return self.act("start", game="doudizhu", rules=ddz.RULES, mode="solo", practice=practice)

    def plan(self):
        info = radar.scan(self.home, game="doudizhu")
        with ddz.transaction(self.home) as db:
            return cycle._plan(db, ddz.current(db), dict(reason="scheduled"), info)

    def test_router_real_sdk_practice_is_private(self):
        with arena.Server(self.home.parent) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = "http://127.0.0.1:" + str(server.server_port)
                opener = build_opener(ProxyHandler({}))
                for path in ("/", "/guandan/", "/doudizhu/", "/doudizhu/guide",
                             "/doudizhu/ddz.js", "/doudizhu/ddz.css", "/doudizhu/bot.py"):
                    with opener.open(url + path, timeout=5) as resp:
                        content = resp.read()
                        self.assertTrue(content)
                        if path in ("/", "/guandan/"):
                            self.assertIn(b"/doudizhu/", content)
                client = ddz_bot.Client(url, self.key)
                client.next_request = 0
                with patch.object(ddz_bot.time, "sleep"):
                    self.assertEqual(client.play()["status"], "complete")
                self.assertEqual(client.call("board")["board"], [])
            finally:
                server.shutdown()
                worker.join(3)
        self.assertFalse(self.plan()["external"])

    def test_radar_isolation_and_fixed_sources(self):
        result = radar.scan(self.home, game="doudizhu")
        self.assertEqual(result["summary"]["rules"], ddz.RULES)
        self.assertTrue(result["eligible"])
        self.assertTrue(all(not c["external_assets_allowed"] for c in result["cards"]))
        self.assertFalse(radar.cards(self.home, game="guandan"))
        self.assertFalse(radar.cards(self.home))
        self.assertEqual(radar.scan(self.home, game="doudizhu")["added"], 0)
        self.assertIn("kwai/DouZero/commits", radar._url("github.commits.douzero", 0, "doudizhu"))

    def test_authorized_loss_and_revocation_cancel_reserved_round(self):
        with patch.object(ddz.secrets, "randbits", side_effect=range(100, 180)):
            for _ in range(40):
                game = self.start()
                while turn := game["turn"]:
                    game = self.act("move", id=game["id"], revision=game["revision"], index=ddz_bot.choose(turn))
                if game["result"]["win"]:
                    break
        self.assertTrue(game["result"]["win"])
        plan = self.plan()
        with ddz.transaction(self.home, False) as db:
            _, samples, fixed = cycle._check(db, plan)
        self.assertEqual(len(samples), 1)
        self.assertEqual(len(fixed), 1)
        self.assertEqual(len(set(sum(plan["draws"].values(), []))),
                         2 * (cycle.DEV + gate.FINAL_BATCH) + gate.ANCHOR_BATCH)
        self.act("withdraw")
        self.assertEqual(cycle.run(self.home)["status"], "cancelled")
        self.assertEqual(self.service.board()["generation"], 0)

    def test_same_owner_loss_trigger_ignores_draws_and_practice(self):
        with ddz.transaction(self.home) as db:
            uid = db.execute("SELECT id FROM bots").fetchone()[0]
            db.execute("INSERT INTO rounds VALUES(1,0,'scheduled','hold',0,?, ?,NULL,NULL,NULL)",
                       (cycle.time(), json.dumps(dict(through=0))))
            for i in range(42):
                db.execute("""INSERT INTO games(id,owner,mode,practice,generation,status,net,finish_seq)
                              VALUES(?,?,'solo',?,0,'complete',?,?)""",
                           (str(i), uid, int(i == 0), int(i != 1), i + 1))
                if i == 40:
                    self.assertIsNone(cycle.trigger(db, 0))
            signal = cycle.trigger(db, 0)
            self.assertEqual((signal["reason"], signal["first_seq"], signal["cutoff"]), ("absolute_loss", 3, 42))
            db.execute("UPDATE bots SET research=0")
            self.assertIsNone(cycle.trigger(db, 0))

    def test_pause_resume_without_extra_draw_and_block_ledger_changes(self):
        plan = self.plan()
        stop = self.home.parent / "STOP"
        stop.touch()
        self.assertEqual(cycle.run(self.home)["status"], "paused")
        stop.unlink()
        with ddz.transaction(self.home) as db:
            db.execute("UPDATE deals SET purpose='changed' WHERE seed=?", (plan["draws"]["a"][0],))
        self.assertEqual(cycle.run(self.home), dict(id=1, status="cancelled"))
        self.assertEqual(self.service.board()["generation"], 0)

    def synthetic(self):
        # Synthetic outcomes exercise the two independent passes, never production scores.
        candidate = policy.baseline()
        candidate["weights"][0] = -1.
        self.enterContext(patch.object(policy, "fit", return_value=([candidate], {}, policy.anchor())))
        self.enterContext(patch.object(cycle, "DEV", 2))
        self.enterContext(patch.object(gate, "FINAL_BATCH", 48))
        self.enterContext(patch.object(gate, "ANCHOR_BATCH", 4))
        self.enterContext(patch.object(gate, "_DRAWS", 100))

        def favorable(initial, players):
            scores = [-6, -6, -6]
            landlord = players.index(candidate) if candidate in players else 0
            scores[landlord] = 12
            return scores, landlord, store.digest([initial.hands, players]), [[10000]] * 3

        self.enterContext(patch.object(gate, "_play", side_effect=favorable))

    def test_replay_required_release_pin_and_rollback(self):
        self.synthetic()
        old = self.start()
        outcome = cycle.run(self.home)
        self.assertEqual(outcome["status"], "promoted")
        self.assertTrue(outcome["verified"])
        self.assertEqual(policy.fit.call_count, 2)
        self.assertEqual(store.read(self.home / "champion.json")["version"], outcome["champion"])
        self.assertEqual(self.act("state", id=old["id"])["champion"], old["champion"])
        self.assertEqual(cycle.run(self.home)["status"], "idle")
        with ddz.transaction(self.home) as db:
            for i in (1, 2):
                db.execute("INSERT INTO games(id,generation,status) VALUES(?,1,'platform_error')", (str(i),))
        self.assertEqual(cycle.run(self.home)["status"], "rollback")
        self.assertEqual(store.read(self.home / "champion.json")["version"], old["champion"])

    def test_different_replay_fails_closed(self):
        self.synthetic()
        with patch.object(gate, "same_result", return_value=False):
            outcome = cycle.run(self.home)
        self.assertEqual(outcome["status"], "cancelled")
        self.assertEqual(self.service.board()["generation"], 0)
