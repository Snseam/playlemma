"""Isolated PP45 integration tests. Only synthetic seeds and temporary databases."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from evolution import arena
from evolution.bot import Client, choose
from pp45.engine import deal, parse, State
from pp45.player import View


@contextmanager
def rejected(code):
    try:
        yield
    except arena.Problem as error:
        if error.code != code:
            raise
    else:
        raise AssertionError(f"expected HTTP {code}")


def body(turn, index=0):
    return dict(turn_id=turn["turn_id"], revision=turn["revision"], index=index)


class ArenaTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.runtime = Mock()
        self.runtime.status.return_value = {"champion": "v-1"}
        self.runtime.match_policy.return_value = ("v-1", lambda view: 0)
        self.runtime.load_policy.return_value = lambda view: 0
        self.enterContext(patch.dict(sys.modules, {"evolution.runtime": self.runtime}))
        self.a = arena.Arena(self.home)
        self.token = self.register()

    def register(self, **prefs):
        return self.a.register(dict(name="测试者", version="bot1", **prefs))["token"]

    def post(self, path, data=None):
        return self.a.request("POST", path, self.token, data)

    def get(self, path):
        return self.a.request("GET", path, self.token)

    def start(self, key="key", **options):
        g = self.post("challenges", dict(idempotency_key=key, **options))
        self.mid = g["id"]
        self.path = "matches/" + self.mid
        self.post("challenges/" + self.mid + "/accept")
        return self.get(self.path)

    def finish(self, turn):
        while turn["type"] == "turn":
            self.post(self.path + "/actions", body(turn, choose(turn)))
            turn = self.get(self.path)
        return turn

    def alter(self, **fields):
        with self.a.transaction() as db:
            g = arena.row_game(db.execute("SELECT data FROM games WHERE id=?", (self.mid,)).fetchone())
            arena.save(db, g | fields)

    def test_public_private_and_replay(self):
        self.token = self.register(public=True)
        turn = self.start()
        self.assertEqual(turn["revision"], len(turn["view"]["history"]))
        self.assertTrue(turn["actions"])
        self.assertEqual(set(turn["view"]), {"hand", "counts", "target", "history", "bombs_by_seat"})
        with rejected(409):
            self.get(self.path + "/replay")
        result = self.finish(turn)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["base_points"] + result["bomb_points"], result["net"])
        self.assertEqual(sum(result["scores"]), 0)
        replay = self.get(self.path + "/replay")
        self.assertEqual(len(replay["frames"]), result["revision"] + 1)
        for i, f in enumerate(replay["frames"]):
            self.assertEqual(f["revision"], i)
            self.assertEqual(len(f["view"]["history"]), i)
            self.assertEqual(len(f["view"]["hand"]), f["view"]["counts"][f["seat"]])
            if f["actor"] != f["seat"]:
                self.assertFalse(f["actions"])
                self.assertNotIn("choice", f)
            else:
                self.assertTrue(0 <= f["choice"] < len(f["actions"]))
        self.assertNotIn("seed", json.dumps(replay))
        self.post(self.path + "/review")
        self.assertEqual(self.get(self.path)["review"], "requested")
        self.runtime.observe.assert_called_once()
        event = self.runtime.observe.call_args.args[1]
        self.assertFalse(event["research"])
        self.assertFalse(event["training"])
        self.assertFalse({"seed", "moves", "seat"} & event.keys())
        self.assertEqual(event["net"], -result["net"])
        self.assertEqual(event["win"], not result["win"])
        board = self.get("board")
        self.assertEqual(board["standings"][0]["complete"], 1)
        for key in ("seed", "hand", "history", "token", "owner", "opponent", self.mid, self.token):
            self.assertNotIn(key, json.dumps(board))
        self.post("settings", {"public": False})
        self.assertFalse(self.get("board")["standings"])

    def test_invite_cooldown_decline_and_revoke(self):
        self.assertEqual(arena.invite(self.home)["count"], 0)
        self.token = self.register(invites=True)
        with ThreadPoolExecutor(3) as pool:
            runs = list(pool.map(arena.invite, [self.home] * 3))
        self.assertEqual(sum(r["count"] for r in runs), 1)
        g = self.get("me")["games"][0]
        self.assertEqual(g["source"], "platform")
        self.assertNotIn("seat", g)
        self.assertNotIn("seed", g)
        with rejected(409):
            self.post("challenges/" + g["id"] + "/accept", {"version": "new"})
        self.post("challenges/" + g["id"] + "/decline")
        self.assertFalse(self.get("me")["settings"]["invites"])
        self.post("settings", {"invites": True})
        self.assertEqual(arena.invite(self.home)["count"], 0)
        self.post("revoke")
        with rejected(401):
            self.get("me")
        self.assertEqual(arena.invite(self.home)["count"], 0)
        self.runtime.observe.assert_not_called()

    def test_pending_expiry_limits_and_withdrawal(self):
        self.token = self.register(daily_limit=2, invites=True)
        mid = arena.invite(self.home)["invitations"][0]["challenge_id"]
        self.post("settings", {"invites": False})
        with rejected(409):
            self.post(f"challenges/{mid}/accept")
        req = {"idempotency_key": "A"}
        self.mid = self.post("challenges", req)["id"]
        self.assertEqual(self.post("challenges", req)["id"], self.mid)
        with rejected(409):
            self.post("challenges", req | {"practice": True})
        with rejected(409):
            self.post("challenges", {"idempotency_key": "B"})
        self.alter(expires=0)
        self.a.tick()
        self.assertEqual(self.get("challenges/" + self.mid)["status"], "expired")
        with rejected(429):
            self.post("challenges", {"idempotency_key": "B"})
        with rejected(400):
            self.register(daily_limit=True)
        with rejected(400):
            self.register(training=True)
        with rejected(400):
            self.register(public="yes")

    def test_expired_invite_stops_until_opt_in(self):
        self.token = self.register(invites=True, cooldown=60)
        self.mid = arena.invite(self.home)["invitations"][0]["challenge_id"]
        self.alter(expires=0)
        self.assertEqual(arena.invite(self.home)["count"], 0)
        self.assertFalse(self.get("me")["settings"]["invites"])
        self.assertEqual(self.get("challenges/" + self.mid)["status"], "expired")
        self.runtime.match_policy.assert_not_called()

    def test_no_cross_read_or_write(self):
        turn = self.start()
        outsider = self.register()
        for path, payload in ((self.path, None), (self.path + "/events", None),
                              (self.path + "/actions", body(turn)), (self.path + "/replay", None),
                              ("challenges/" + self.mid + "/accept", {})):
            for token, code in (("", 401), (outsider, 404)):
                with rejected(code):
                    self.a.request("GET" if payload is None else "POST", path, token, payload)
        self.assertEqual(self.get(self.path)["revision"], turn["revision"])
        self.finish(turn)
        with rejected(404):
            self.a.request("GET", self.path + "/replay", outsider)
        self.assertFalse(self.a.request("GET", "board")["reports"])

    def test_concurrent_retransmit_restart_and_event_cursor(self):
        turn = self.start()
        revision = turn["revision"]
        path, request = self.path + "/actions", body(turn)
        with ThreadPoolExecutor(5) as pool:
            receipts = list(pool.map(lambda _: self.post(path, request), range(5)))
        self.assertTrue(all(r == receipts[0] for r in receipts))
        self.assertTrue(receipts[0]["accepted"])
        with rejected(409):
            self.post(path, body(turn, 999))
        with rejected(409):
            self.post(path, request | {"turn_id": "old"})
        following = self.get(self.path)
        self.assertEqual(following["revision"], revision + 2)
        self.a = arena.Arena(self.home)
        self.assertEqual(self.post(path, request), receipts[0])
        resumed = self.a.request("GET", self.path + "/events", self.token, after=revision)
        self.assertEqual([e["seq"] for e in resumed["events"]], [revision + 1, revision + 2])
        self.assertEqual(resumed["view"], following["view"])
        self.assertLessEqual(resumed["remaining_ms"], following["remaining_ms"])
        self.runtime.match_policy.return_value = ("v-2", lambda v: 1)
        self.finish(resumed)
        self.runtime.load_policy.assert_called_once_with(self.home, "v-1")
        self.assertEqual(self.get(self.path)["version"], "v-1")
        self.assertEqual(self.post(path, request), receipts[0])
        self.runtime.observe.assert_called_once()
        self.assertGreaterEqual(self.runtime.observe.call_args.args[1]["latency_ms"], 0)

    def test_invalid_action_timeout_clock_and_forfeit(self):
        self.token = self.register(public=True, research=True)
        turn = self.start("invalid")
        bad = body(turn, True)
        receipt = self.post(self.path + "/actions", bad)
        self.assertFalse(receipt["accepted"])
        self.assertEqual(self.post(self.path + "/actions", bad), receipt)
        self.assertEqual(self.get(self.path)["status"], "invalid")
        self.start("timeout")
        self.alter(budget=-1)
        self.a.tick()
        self.assertEqual(self.get(self.path)["status"], "timeout")
        self.start("dispute")
        self.alter(wall=0)
        self.a.tick()
        self.assertEqual(self.get(self.path)["status"], "disputed")
        self.start("quit")
        self.post(self.path + "/forfeit")
        self.assertEqual(self.get(self.path)["status"], "forfeit")
        self.assertEqual(self.runtime.observe.call_count, 4)
        for call in self.runtime.observe.call_args_list:
            event = call.args[1]
            self.assertIsNone(event["win"])
            self.assertIsNone(event["net"])
            self.assertNotIn("moves", event)
            self.assertNotIn("seed", event)
        entry = self.get("board")["standings"][0]
        self.assertEqual((entry["complete"], entry["penalties"], entry["interrupted"]), (0, 3, 1))
        self.assertEqual((entry["win_rate"], entry["net"], entry["conservative_net"]), (0, 0, -180))

    def test_platform_failure_and_outbox_retry(self):
        self.runtime.match_policy.return_value = ("broken", Mock(side_effect=RuntimeError("internal")))
        self.runtime.observe.side_effect = RuntimeError("private error")
        result = self.finish(self.start())
        self.assertEqual(result["status"], "platform_error")
        self.assertIsNone(result["scores"])
        self.runtime.observe.assert_called_once()
        self.runtime.observe.side_effect = None
        with self.a.transaction() as db:
            db.execute("UPDATE games SET retry=0")
        arena.Arena(self.home).tick()
        self.a.tick()
        self.assertEqual(self.runtime.observe.call_count, 2)
        self.assertEqual(*self.runtime.observe.call_args_list)

    def test_platform_invalid_is_not_client_penalty(self):
        self.token = self.register(public=True)
        self.runtime.match_policy.return_value = ("broken", lambda view: len(view.actions))
        result = self.finish(self.start())
        self.assertEqual(result["status"], "platform_invalid")
        self.assertIsNone(result["discipline"])
        self.assertEqual(self.runtime.observe.call_args.args[1]["status"], "platform_invalid")
        entry, = self.get("board")["standings"]
        self.assertEqual((entry["penalties"], entry["interrupted"]), (0, 1))

    def test_server_outage_is_not_a_client_loss(self):
        self.start()
        self.alter(budget=-1)
        arena.invite(self.home)
        with arena.Server(self.home):
            self.assertEqual(self.get(self.path)["status"], "disputed")
        self.runtime.observe.assert_called_once()
        self.assertIsNone(self.runtime.observe.call_args.args[1]["win"])

    def test_hidden_hands_and_forced_pass(self):
        a = State((parse("44"), parse("AK")), 1)
        a = a.play(next(m for m in a.actions() if m.cards == parse("A")))
        b = replace(a, hands=(a.hands[0], parse("Q")))
        self.assertEqual(View.from_state(a), View.from_state(b))
        visible = arena.frame(a, 0)
        self.assertEqual(visible, arena.frame(b, 0))
        self.assertEqual(visible["actions"], [dict(index=0, kind="pass", cards="", rank=0)])
        self.assertEqual(visible["view"]["history"], [[1, "single", "A", 14]])

    def test_replay_rejects_changed_action_table(self):
        self.finish(self.start())
        with self.a.transaction() as db:
            g = arena.row_game(db.execute("SELECT data FROM games WHERE id=?", (self.mid,)).fetchone())
            g["steps"][0]["hash"] = "changed"
            arena.save(db, g)
        with rejected(409):
            self.get(self.path + "/replay")

    def test_stratified_fresh_deals_and_authorization(self):
        self.token = self.register(research=True, training=True, experimental=True)
        pairs, hands = set(), set()
        for i in range(4):
            result = self.finish(self.start(str(i)))
            event = self.runtime.observe.call_args.args[1]
            self.assertTrue(event["training"] and event["research"] and event["experimental"])
            self.assertEqual(event["seat"], 1 - result["seat"])
            s = deal(event["seed"])
            pairs.add((s.turn, event["seat"]))
            hands.add(tuple(sorted(s.hands)))
            for index in event["moves"]:
                s = s.play(s.actions()[index])
            self.assertEqual(s.scores[event["seat"]], event["net"])
        self.assertEqual((len(pairs), len(hands)), (4, 4))
        self.finish(self.start("practice", practice=True))
        self.assertFalse(self.runtime.observe.call_args.args[1]["research"])
        self.assertFalse(self.get("board")["reports"])

    def test_http_external_clients_and_limits(self):
        with self.assertRaises(ValueError):
            arena.Server(self.home, "0.0.0.0")
        with self.assertRaises(ValueError):
            arena.Server(self.home, origin="http://other.test")
        with arena.Server(self.home, origin="https://cards.test") as server:
            t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
            t.start()
            base = f"http://127.0.0.1:{server.server_port}"
            urlopen = build_opener(ProxyHandler({})).open
            try:
                clients = [Client(base), Client(base)]
                for i, client in enumerate(clients):
                    client.token = client.call("register", dict(name="bot", version=f"v{i}", public=True,
                                                                 invites=bool(i), speed=("fast", "slow")[i]))["token"]
                self.assertEqual(arena.invite(self.home)["count"], 1)
                with ThreadPoolExecutor(2) as pool:
                    a = pool.submit(clients[0].run, "play", False, 0)
                    b = pool.submit(clients[1].run, "watch", False, 0, lambda turn: 0)
                    results = a.result(), b.result()
                self.assertTrue(all(g["status"] == "complete" for g in results))
                board = Client(base).call("board")
                self.assertEqual({r["speed"] for r in board["standings"]}, {"fast", "slow"})
                with urlopen(Request(base,headers={"Host":"cards.test","Origin":"https://cards.test"})) as response:
                    self.assertEqual(response.status,200)
                with self.assertRaisesRegex(RuntimeError, "404"):
                    clients[1].call("matches/" + results[0]["id"] + "/replay")
                with self.assertRaisesRegex(RuntimeError, "413"):
                    clients[1].call("challenges", {"padding": "x" * 4200})
                for path in ("/", "/arena.js", "/arena.css", "/bot.py", "/ARENA.md"):
                    with urlopen(base + path) as response:
                        self.assertTrue(response.read())
                        self.assertEqual(response.headers["Cache-Control"], "no-store")
                for path, headers, code in (("/../arena.py", {}, 404), ("/", {"Origin": "https://other.test"}, 403),
                                            ("/", {"Host": "other.test"}, 403),
                                            ("/", {"Host":"cards.test","Origin":"https://foreign.test"},403)):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(base + path, headers=headers))
                    error.exception.close()
                    self.assertEqual(error.exception.code, code)
            finally:
                server.shutdown()
                t.join()


class RuntimeWiringTests(unittest.TestCase):
    def test_release_pin_and_consent_inbox(self):
        from evolution import runtime
        from evolution.store import reserve
        policy = Mock()
        policy.player.return_value = lambda view: 0
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"evolution.policies": policy}):
            home = Path(tmp)
            a = arena.Arena(home)
            token = a.register(dict(name="测试", version="private-1", research=True))["token"]
            mid = a.request("POST", "challenges", token, {"idempotency_key": "test"})["id"]
            a.request("POST", f"challenges/{mid}/accept", token, {})
            path = "matches/" + mid
            turn = a.request("GET", path, token)
            while turn["type"] == "turn":
                a.request("POST", path + "/actions", token, body(turn, choose(turn)))
                turn = a.request("GET", path, token)
            self.assertEqual(turn["status"], "complete")
            self.assertEqual(runtime.status(home)["events"], 1)
            sample, = runtime.examples(home)
            self.assertEqual(sample["id"], mid)
            self.assertFalse(sample["training"])
            self.assertEqual(sample["net"], -turn["net"])
            self.assertFalse(a.request("GET", "board")["reports"])
            with self.assertRaises(ValueError):
                reserve(home, "another-use", 1, [sample["seed"]])
            a.request("POST", "settings", token, {"research":False})
            runtime.observe(home, sample)
            self.assertEqual(runtime.examples(home), [])
            self.assertEqual(runtime.status(home)["eligible"], 0)


if __name__ == "__main__":
    unittest.main()
