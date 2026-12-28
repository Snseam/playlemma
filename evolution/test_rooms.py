"""No external service, model, archive, or training required for room protocol tests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import json
import shutil
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from evolution import arena, bot, rooms, runtime, store
from evolution.ops import pack
from pp45.engine import State, parse
from pp45.player import View


def action(turn, index=None):
    body = {k: turn[k] for k in ("hand_id", "turn_id", "legal_hash", "revision")}
    return dict(body, index=bot.choose(turn) if index is None else index)


class RoomTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.engine = self.enterContext(patch("evolution.room_rules.engine_id", return_value="fixture"))
        self.policy = self.enterContext(patch("evolution.runtime.load_policy", return_value=lambda view: 0))
        self.arena = arena.Arena(self.home)
        self.token = self.arena.register(dict(name="甲", version="bot-1", daily_limit=20,
                                              public=True, research=True, training=True,
                                              experimental=True))["token"]
        self.spec = bot.room_spec("bot-1", 8, "slow")

    def get(self, path, **kwargs):
        return self.arena.rooms.request("GET", path, self.token, **kwargs)

    def post(self, path, data=None, key=None):
        return self.arena.rooms.request("POST", path, self.token, data, key=key)

    @contextmanager
    def rejected(self, code):
        with self.assertRaises(arena.Problem) as error:
            yield
        self.assertEqual(error.exception.code, code)

    def pending(self, key="build"):
        self.offer = self.post("rooms/preview", self.spec)
        self.confirm = dict(client_version="bot-1", contract_hash=self.offer["contract_hash"])
        self.creation = dict(self.confirm, offer_id=self.offer["offer_id"])
        self.created = self.post("rooms", self.creation, key=key)
        self.rid = self.created["room_id"]
        self.path = "rooms/" + self.rid

    def start(self):
        self.pending()
        self.accepted = self.post(self.path + "/accept", self.confirm)
        return self.get(self.path)

    def finish(self, turn):
        while turn.get("type") == "turn":
            self.assertEqual(turn["actor"], turn["seat"])
            self.assertTrue(turn["actions"])
            result = self.post(self.path + "/actions", action(turn))
            self.assertTrue(result["accepted"])
            turn = self.get(self.path)
        self.assertEqual(turn["status"], "complete")
        return turn

    def edit(self, fn):
        with self.arena.transaction() as db:
            room = arena.row_game(db.execute("SELECT data FROM rooms WHERE id=?", (self.rid,)).fetchone())
            fn(room)
            rooms.save(db, room)

    def test_normalized_terms_and_explicit_no_downgrade(self):
        catalog = self.get("games/pp45/templates")
        self.assertEqual(catalog["hands"], [8, 10])
        self.assertEqual(self.get("templates/" + catalog["template"]), catalog)
        catalog["changes"]["effective_bomb_points"] = 5
        self.assertEqual(self.get("games/pp45/templates")["changes"], self.spec["changes"])
        first = self.post("rooms/preview", self.spec)
        self.assertEqual(first["status"], "READY")
        minimal = dict(self.spec, format=dict(hands=8))
        del minimal["changes"], minimal["consent"]
        second = self.post("rooms/preview", minimal)
        self.assertEqual(first["request"], second["request"])
        self.assertEqual(first["binding_id"], second["binding_id"])
        self.assertNotEqual(first["contract_hash"], second["contract_hash"])
        longer = self.post("rooms/preview", dict(minimal, format=dict(hands=10)))
        self.assertEqual(first["rules_id"], longer["rules_id"])
        self.assertEqual(first["policy_id"], longer["policy_id"])
        for name in ("format_id", "track_id", "binding_id"):
            self.assertNotEqual(first[name], longer[name])
        challenge = self.post("rooms/preview", dict(self.spec, mode="challenge", opponent={"selection": "champion"}))
        self.assertEqual(challenge["status"], "PRACTICE_ONLY")
        self.assertNotIn("offer_id", challenge)
        self.assertFalse(self.get("me")["rooms"])
        self.assertFalse((self.home / "league.sqlite3").exists())

    def test_closed_schema_types_conflicts_and_identity(self):
        cases = [
            (dict(changes={"effective_bomb_points": 5}), "/changes/effective_bomb_points"),
            (dict(changes={"shutout_extra": 15.0}), "/changes/shutout_extra"),
            (dict(format={"hands": True}), "/format/hands"),
            (dict(format={"hands": [8, 10]}), "/format/hands"),
            (dict(format={"hands": 8, "next_leader": "positive_net"}), "/format/next_leader"),
            (dict(dealer="unknown"), "/dealer"),
            (dict(objective="room_win"), "/objective"),
            (dict(mode="challenge"), "/opponent/selection"),
            (dict(opponent={}), "/opponent/selection"),
            (dict(consent={"training": True}), "/consent/training"),
            (dict(consent={"research": 0}), "/consent/research"),
            (dict(script="unsupported"), "/script")]
        for change, path in cases:
            with self.subTest(change=change), self.assertRaises(arena.Problem) as err:
                self.post("rooms/preview", self.spec | change)
            self.assertEqual(err.exception.code, 422)
            self.assertEqual(err.exception.details["issues"][0]["path"], path)
        with self.rejected(409):
            self.post("rooms/preview", dict(self.spec, client_version="other"))

    def test_private_proposals_never_become_rules_or_deals(self):
        data = dict(client_version="bot-1", template=self.spec["template"], category="format",
                    description="每房 6 局")
        item = self.post("proposals", data)
        path = "proposals/" + item["proposal_id"]
        self.assertEqual(self.post("proposals", dict(data, description=" 每房 6 局 ")), item)
        self.assertEqual(self.get(path), item)
        other = self.arena.register(dict(name="乙", version="bot-1"))["token"]
        with self.rejected(404):
            self.arena.rooms.request("GET", path, other)
        self.assertEqual(self.arena.rooms.request("GET", "me", other)["proposals"], [])
        self.assertEqual(self.get("me")["proposals"], [item])
        self.assertNotIn("proposals", self.arena.request("GET", "me", self.token))
        for change in (dict(description=" "), dict(description="a" * 241),
                       dict(category=[]), dict(script="x")):
            with self.rejected(422):
                self.post("proposals", data | change)
        with self.rejected(422):
            self.post("rooms/preview", dict(self.spec, format={"hands": 6}))
        for n in range(7):
            self.post("proposals", dict(data, description=f"房规 {n}"))
        with self.rejected(429):
            self.post("proposals", dict(data, description="超出限额"))
        self.assertEqual(self.get("me")["rooms"], [])
        self.assertFalse((self.home / "league.sqlite3").exists())
        self.assertEqual(runtime.status(self.home)["events"], 0)

    def test_ownership_idempotence_and_stale_contract(self):
        self.pending()
        self.assertEqual(self.created, self.post("rooms", self.creation, key="build"))
        pending = self.get(self.path)
        self.assertFalse(set(pending) & {"seat", "first", "view", "seeds"})
        with self.rejected(409):
            self.post("rooms", dict(self.creation, contract_hash="bad"), key="build")
        with self.rejected(409):
            self.post("rooms", self.creation, key="second")
        with self.rejected(409):
            self.post(self.path + "/accept", dict(self.confirm, contract_hash="bad"))
        other = self.arena.register(dict(name="乙", version="bot-1"))["token"]
        for method, suffix in (("GET", ""), ("GET", "/replay"), ("POST", "/accept"), ("POST", "/forfeit")):
            with self.rejected(404):
                self.arena.rooms.request(method, self.path + suffix, other, self.confirm)
        self.engine.return_value = "changed"
        with self.rejected(409):
            self.post(self.path + "/accept", self.confirm)
        self.assertFalse((self.home / "league.sqlite3").exists())
        self.post(self.path + "/decline")
        self.assertEqual(self.get(self.path)["status"], "declined")

    def test_concurrent_accept_and_retransmit_across_restart(self):
        self.pending()
        with ThreadPoolExecutor(max_workers=3) as pool:
            answers = list(pool.map(lambda _: self.post(self.path + "/accept", self.confirm), range(3)))
        self.assertEqual(answers, [answers[0]] * 3)
        with store.registry(self.home) as db:
            draws = db.execute("SELECT seed,tag FROM draws").fetchall()
        self.assertEqual(len(draws), 8)
        self.assertEqual(len({tag for _, tag in draws}), 1)
        turn = self.get(self.path)
        body = action(turn)
        with ThreadPoolExecutor(max_workers=3) as pool:
            receipts = list(pool.map(lambda _: self.post(self.path + "/actions", body), range(3)))
        self.assertEqual(receipts, [receipts[0]] * 3)
        self.arena = arena.Arena(self.home)
        self.arena.recover()
        self.assertEqual(receipts[0], self.post(self.path + "/actions", body))
        self.assertEqual(answers[0], self.post(self.path + "/accept", self.confirm))
        with self.rejected(409):
            self.post(self.path + "/actions", dict(body, index=body["index"] + 1))
        new = self.get(self.path)
        self.assertGreater(new["seq"], turn["seq"])
        self.assertEqual(new["binding_id"], turn["binding_id"])
        with self.rejected(409):
            self.post(self.path + "/actions", dict(action(new), legal_hash="stale"))
        with self.rejected(409):
            self.get(self.path + "/replay")

    def test_both_lengths_settle_replay_and_stay_out_of_training(self):
        self.check_lengths(15)
        self.assertTrue(self.policy.called)
        self.assertTrue(all(c.args[1] == "deep" for c in self.policy.call_args_list))

    def test_independent_16_card_rooms(self):
        self.engine.side_effect = AssertionError("unexpected native engine")
        self.check_lengths(16)
        self.policy.assert_not_called()

    def check_lengths(self, size):
        for length in (8, 10):
            self.spec = bot.room_spec("bot-1", length, "slow", size)
            self.pending(key=str(length))
            self.post(self.path + "/accept", self.confirm)
            turn = self.get(self.path)
            first = action(turn)
            receipt = self.post(self.path + "/actions", first)
            turn = self.get(self.path)
            while turn["hand_no"] < 5:
                self.post(self.path + "/actions", action(turn))
                turn = self.get(self.path)
            # A promotion between hands must not retarget a pinned practice room.
            original = turn["binding_id"]
            with runtime._transaction(self.home, mirror=False) as db:
                db.execute("UPDATE releases SET champion=? WHERE id=1", ("specialist",))
            self.arena = arena.Arena(self.home)
            self.arena.recover()
            self.assertEqual(self.post(self.path + "/actions", first), receipt)
            self.assertEqual(self.get(self.path)["seq"], turn["seq"])
            with self.rejected(409):
                self.post(self.path + "/actions", dict(action(turn), hand_id=first["hand_id"]))
            result = self.finish(turn)
            rows = result["settlements"]
            self.assertEqual(len(rows), length)
            self.assertEqual([r["leader"] for r in rows[1:]], [r["finisher"] for r in rows[:-1]])
            self.assertEqual(result["net"], sum(g["net"][result["seat"]] for g in rows))
            self.assertEqual(sum(result["scores"]), 0)
            self.assertEqual(result["binding_id"], original)
            self.assertEqual(result["cards_per_seat"], size)
            self.assertEqual(result["game"], self.spec["game"])
            events = self.get(self.path + "/events", after=receipt["seq"])["events"]
            self.assertEqual([e["seq"] for e in events], list(range(receipt["seq"] + 1, result["seq"] + 1)))
            with self.rejected(409):
                self.get(self.path + "/events", after=result["seq"] + 1)
            rep = self.get(self.path + "/replay")
            self.assertEqual(len(rep["frames"]), result["seq"] + length)
            self.assertEqual(rep["frames"][-1]["room"]["future_hands"], 0)
            self.assertEqual([f["view"]["counts"] for f in rep["frames"] if not f["revision"]],
                             [[size, size]] * length)
            for frame in rep["frames"]:
                self.assertEqual(len(frame["view"]["hand"]), len(set(frame["view"]["hand_codes"])))
                if frame["actor"] != result["seat"]:
                    self.assertFalse(frame["actions"])
                    self.assertNotIn("choice", frame)
            for field in ("seeds", "seed", "owner", "draw_tag", "token", "steps", "legal_hash"):
                self.assertNotIn('"' + field + '"', json.dumps(rep))
            self.assertFalse(any(rep["contract"]["request"]["consent"].values()))
            self.post(self.path + "/review")
            self.assertEqual(self.get(self.path)["review"], "requested")
        self.arena.flush()
        self.assertEqual(runtime.status(self.home)["events"], 0)
        self.assertFalse(runtime.examples(self.home))
        self.assertFalse(self.arena.request("GET", "board")["reports"])
        self.assertFalse(self.arena.request("GET", "me", self.token)["games"])
        synthetic = store.reserve(self.home, "synthetic", 1)
        pack.export(self.home, self.home / "bundle")
        self.assertEqual(store.read(self.home / "bundle/spent.json")["seeds"], synthetic)
        with self.rejected(429):
            self.pending("over")

    def test_catalog_and_mismatched_rules(self):
        catalog = self.arena.rooms.request("GET", "games/pp45/rule-catalog")["templates"]
        self.assertEqual([c["cards_per_seat"] for c in catalog], [15, 16])
        for c in catalog:
            self.assertEqual(c, self.get("templates/" + c["template"]))
            self.assertEqual(c, self.get("games/" + c["game"] + "/templates"))
            self.assertEqual(c["cards_per_seat"] * 3, len(set(c["deck_codes"])))
            self.assertIn("def next_leader", c["python_example"])
        self.spec = bot.room_spec("bot-1", 8, "slow", 16)
        self.pending()
        self.assertEqual(self.offer["version"], "public-16-v1")
        self.assertIn("/aaa_bomb", [x["path"] for x in self.offer["diff"]])
        self.post(self.path + "/accept", self.confirm)
        self.edit(lambda r: r["games"][0].update(rules=arena.RULES))
        self.arena.recover()
        self.assertEqual(self.get(self.path)["status"], "disputed")
        with self.rejected(409):
            self.get(self.path + "/replay")

    def test_finisher_leads_even_with_negative_score_and_tie_has_no_winner(self):
        contract = self.post("rooms/preview", self.spec)
        room = dict(id="fixture", created=0, games=[], seeds=[8, 9], seat=1, speed="slow",
                    status="playing", contract=dict(contract, units=2))
        rooms.new_hand(room, 0)
        s = State((parse("9"), parse("345")), turn=0, bombs=(0, 1))
        rooms.play(room, s, 0, .01)
        g, next_g = room["games"]
        self.assertEqual(rooms.settlement(g)["net"], [-7, 7])
        self.assertEqual(next_g["first"], 0)
        s = State((parse("8"), parse("3456789")), turn=0)
        rooms.play(room, s, 0, .01)
        self.assertEqual(room["status"], "complete")
        self.assertEqual(rooms.totals(room["games"]), [0, 0])
        self.assertEqual(rooms.summary(room)["net"], 0)
        self.assertIsNone(rooms.summary(room)["winner"])

    def test_restore_after_reservation_uses_the_same_deals(self):
        self.pending()
        reserve = store.reserve

        def crash(*args):
            reserve(*args)
            raise RuntimeError("lost after reserve")

        with patch.object(store, "reserve", crash), self.assertRaises(RuntimeError):
            self.post(self.path + "/accept", self.confirm)
        with store.registry(self.home) as db:
            seeds = list(db.execute("SELECT seed FROM draws ORDER BY idx"))
        self.post(self.path + "/accept", self.confirm)
        with store.registry(self.home) as db:
            self.assertEqual(list(db.execute("SELECT seed FROM draws ORDER BY idx")), seeds)

    def test_quota_shared_with_v1_and_revoke_closes_room(self):
        self.pending()
        with self.rejected(409):
            self.arena.request("POST", "challenges", self.token, dict(idempotency_key="one"))
        self.post(self.path + "/accept", self.confirm)
        self.post("revoke")
        with self.rejected(401):
            self.get(self.path)
        with self.arena.transaction() as db:
            self.assertEqual(db.execute("SELECT status FROM rooms").fetchone()[0], "forfeit")

    def test_changes_to_replay_are_detected(self):
        self.finish(self.start())
        self.edit(lambda r: r["games"][1]["steps"][0].update(hash="different"))
        with self.rejected(409):
            self.get(self.path + "/replay")

    def test_recover_verifies_earlier_hands_and_unplayed_deals(self):
        turn = self.start()
        while turn["hand_no"] == 1:
            self.post(self.path + "/actions", action(turn))
            turn = self.get(self.path)
        self.edit(lambda r: r["games"][0]["steps"][0].update(hash="changed"))
        self.arena.recover()
        self.assertEqual(self.get(self.path)["status"], "disputed")
        self.pending("ledger")
        self.post(self.path + "/accept", self.confirm)
        def change_final_deal(room):
            room["seeds"][-1] += 1

        self.edit(change_final_deal)
        self.arena.recover()
        self.assertEqual(self.get(self.path)["status"], "disputed")
        with self.rejected(409):
            self.get(self.path + "/replay")

    def test_expired_offer_settings_cancellation_and_unavailable_baseline(self):
        self.pending()
        self.arena.request("POST", "settings", self.token, {"invites": True})
        self.assertEqual(self.get(self.path)["status"], "cancelled")
        self.pending("expire")
        with patch.object(rooms.time, "time", return_value=self.offer["expires"] + 1):
            self.assertEqual(self.get(self.path)["status"], "expired")
        with self.rejected(409):
            self.post(self.path + "/accept", self.confirm)
        with runtime._transaction(self.home, mirror=False) as db:
            db.execute("INSERT INTO blocked VALUES('deep','fixture')")
        with self.rejected(503):
            self.post("rooms/preview", self.spec)
        self.assertFalse((self.home / "league.sqlite3").exists())

    def test_mismatched_engine_on_restart_stops_play(self):
        self.start()
        self.engine.return_value = "other"
        self.arena = arena.Arena(self.home)
        self.arena.recover()
        self.assertEqual(self.get(self.path)["status"], "disputed")

    def test_clock_and_discipline_never_fabricate_a_natural_score(self):
        turn = self.start()
        self.post(self.path + "/actions", action(turn, -1))
        result = self.get(self.path)
        self.assertEqual(result["discipline"], "invalid")
        self.assertIsNone(result["net"])
        self.assertIsNone(result["winner"])
        self.assertFalse(result["settlements"])
        self.pending("clock")
        self.post(self.path + "/accept", self.confirm)
        self.edit(lambda r: r["games"][-1].update(budget=-1))
        self.arena.recover()
        self.assertEqual(self.get(self.path)["status"], "disputed")

    def test_forfeit_wins_against_outstanding_platform_decision(self):
        self.pending()
        entered, release = Event(), Event()

        def delayed(view):
            self.assertIsInstance(view, View)
            entered.set()
            self.assertTrue(release.wait(10))
            return 0

        self.policy.return_value = delayed
        with patch.object(rooms.secrets, "randbelow", side_effect=[1, 0]), ThreadPoolExecutor(1) as pool:
            response = pool.submit(self.post, self.path + "/accept", self.confirm)
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.post(self.path + "/forfeit")["status"], "forfeit")
            finally:
                release.set()
            response.result()
        result = self.get(self.path)
        self.assertEqual(result["status"], "forfeit")
        self.assertEqual(result["seq"], 0)
        self.assertIsNone(result["net"])

    @contextmanager
    def server(self):
        with arena.Server(self.home) as server:
            thread = Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()

    def test_http_bot_and_duplicate_json(self):
        with self.server() as url:
            client = bot.Client(url, self.token)
            req = Request(url + "/arena/v2/rooms/preview", b'{"format":{"hands":8,"hands":10}}',
                          {"Content-Type": "application/json", "Authorization": "Bearer " + self.token})
            with self.assertRaises(HTTPError) as err:
                client.opener.open(req)
            self.assertEqual(err.exception.code, 400)
            err.exception.close()
            self.spec["budget"] = "pp.fast@1"
            self.pending()
            with self.assertRaisesRegex(RuntimeError, "房规"):
                client.room(10)
            with self.assertRaisesRegex(RuntimeError, "房规"):
                client.room(8, cards=16)
            result = client.room(8)
            self.assertEqual(result["room_id"], self.rid)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["settlements"]), 8)

    @unittest.skipUnless(shutil.which("node"), "web integration needs Node with fetch")
    def test_web_client_against_referee(self):
        with patch.object(runtime, "match_policy", return_value=("deep", lambda view: 0)), self.server() as url:
            subprocess.run(["node", Path(__file__).with_name("test_room_client.js"), url],
                           input=json.dumps(self.spec), text=True, check=True, timeout=120)


if __name__ == "__main__":
    unittest.main()
