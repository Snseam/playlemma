"""Offline checks against disposable DDZ ledgers, including cross-process races."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from projects.doudizhu.rules import View, cards, deal, settle
from . import arena, ddz_arena as ddz, ddz_policy, store


class Referee(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "doudizhu"
        self.service = ddz.Arena(self.home)
        self.token = self.service.request("POST", "register", "", dict(
            name="牌手", version="v1", public=True, research=True, training=True,
        ))["token"]
        self.options = dict(game="doudizhu", rules=ddz.RULES, mode="solo", practice=False)

    def call(self, action, data=None, *, service=None, token=None):
        return (service or self.service).request(
            "POST", action, self.token if token is None else token, data if data is not None else {}
        )

    def start(self, seed=1, **options):
        with patch.object(ddz.secrets, "randbits", return_value=seed):
            return self.call("start", self.options | options)

    def row(self):
        with ddz.transaction(self.home, False) as db:
            return db.execute("SELECT * FROM games ORDER BY seq DESC LIMIT 1").fetchone()

    @contextmanager
    def problem(self, code):
        with self.assertRaises(arena.Problem) as raised:
            yield
        self.assertEqual(raised.exception.code, code)

    def test_registration_solo_only_strict_payload_and_owner(self):
        for extra in (dict(training=True), dict(public=1), dict(code="pass"), dict(model={})):
            with self.problem(400):
                self.call("register", dict(name="bot", version="1", **extra))
        for extra in (dict(mode="team"), dict(rules="GD108-v1"), dict(practice=0),
                      dict(game="guandan"), dict(seed=1), dict(model="not allowed")):
            with self.problem(400):
                self.call("start", self.options | extra)
        with self.problem(401):
            self.call("start", self.options, token="")
        g = self.start()
        match = dict(id=g["id"])
        other = self.call("register", dict(name="other", version="1"))["token"]
        with self.problem(404):
            self.call("state", match, token=other)
        for route in ("state", "resign", "move"):
            with self.problem(400):
                self.call(route, dict(match, revision=0, index=0, code="pass"))
        for revision, index, code in [(True, 1, 400), (0, False, 400), (0, -1, 400),
                                      (0, 4, 409), (1, 0, 409)]:
            with self.problem(code):
                self.call("move", dict(match, revision=revision, index=index))
        self.assertEqual(self.row()["moves"], "[]")
        self.assertEqual(self.start(), g)
        with self.problem(409):
            self.start(practice=True)
        with ddz.transaction(self.home, False) as db:
            bot = db.execute("SELECT * FROM bots ORDER BY id DESC LIMIT 1").fetchone()
            self.assertEqual(bot["token"], arena.digest(other))
            self.assertFalse(bot["public"] or bot["research"] or bot["training"])

    def test_bidding_and_play_are_private_and_replay_exactly_with_real_policy(self):
        game = self.start()
        state = deal(1)  # Seat 0 bids first.
        self.assertEqual(game["turn"]["bottom"], [])
        self.assertEqual([m["rank"] for m in game["turn"]["actions"]], [0, 1, 2, 3])
        while game["turn"]:
            while state.turn != 0:
                state = state.step(ddz_policy.choose(state.actor(), ddz_policy.baseline()))
            self.assertEqual(game["seats"], [0])
            self.assertEqual(game["revision"], len(state.history))
            self.assertEqual(game["turn"], ddz.frame(state.actor()))
            self.assertEqual(set(game["turn"]), {
                "seat", "hand", "counts", "landlord", "bottom", "bid", "target", "leader",
                "history", "actions",
            })
            self.assertNotIn("seed", game)
            self.assertNotIn("hands", game)
            first = not state.history
            move = dict(id=game["id"], revision=game["revision"], index=3 if first else 0)
            game = self.call("move", move)
            state = state.step(move["index"])
            if first:
                self.assertEqual(game["turn"]["bottom"], cards(state.bottom))
                self.assertEqual(game["turn"]["landlord"], 0)
                self.assertEqual(len(game["turn"]["hand"]), 20)
                self.assertEqual(game, self.call("move", move, service=ddz.Arena(self.home)))
                with self.problem(409):
                    self.call("move", dict(move, index=0))
        row = self.row()
        final = ddz.replay(row["seed"], json.loads(row["moves"]))
        self.assertEqual(game["status"], "complete")
        self.assertEqual(game["result"]["scores"], settle(final)["scores"])
        self.assertEqual(game["result"]["net"], settle(final)["scores"][0])
        self.assertEqual(game["result"]["win"], row["net"] > 0)
        self.assertFalse(game["result"]["draw"])
        self.assertEqual(game, self.call("state", dict(id=game["id"])))
        self.assertEqual(self.service.board()["board"][0]["net"], row["net"])

    def test_three_passes_never_reveal_bottom_or_count_as_a_loss(self):
        calls = []

        def decline(view, model):
            calls.append(view)
            return 0

        with patch.object(ddz_policy, "choose", decline):
            game = self.start(2)  # The other two seats bid first.
            self.assertEqual([v.seat for v in calls], [1, 2])
            self.assertTrue(all(isinstance(v, View) and not v.bottom for v in calls))
            self.assertEqual(game["turn"]["bottom"], [])
            self.assertEqual(game["turn"]["hand"], cards(deal(2).hands[0]))
            self.assertEqual(game["revision"], 2)
            move = dict(id=game["id"], revision=2, index=0)
            done = self.call("move", move)
        self.assertEqual(done["status"], "complete")
        self.assertIsNone(done["turn"])
        self.assertEqual(done["result"], dict(
            scores=[0, 0, 0], landlord=None, winner=None, draw=True, win=False, net=0, bid=0,
        ))
        self.assertNotIn("bottom", json.dumps(done))
        self.assertEqual(done, self.call("move", move))
        self.assertEqual((self.row()["net"], self.row()["finish_seq"]), (0, 1))
        row = self.service.board()["board"][0]
        self.assertEqual((row["games"], row["wins"], row["draws"], row["forfeits"]), (1, 0, 1, 0))

    def test_farmer_gets_own_raw_score_and_never_sees_partner_hand(self):
        def choose(view, model):
            return 3 if view.landlord is None else 0

        with patch.object(ddz_policy, "choose", choose):
            game = self.start(2)
            while game["turn"]:
                turn = game["turn"]
                self.assertEqual(turn["seat"], 0)
                self.assertEqual(turn["landlord"], 1)
                self.assertEqual(turn["hand"], cards(deal(2).hands[0]))
                self.assertEqual(turn["bottom"], cards(deal(2).bottom))
                game = self.call("move", dict(id=game["id"], revision=game["revision"], index=0))
        # Landlord leads singles and both farmers pass through a spring.
        self.assertEqual(game["result"]["scores"], [-6, 12, -6])
        self.assertEqual(game["result"]["net"], -6)
        self.assertEqual(self.row()["net"], -6)

    def test_rotation_quotas_deadlines_and_withdrawal(self):
        self.service = ddz.Arena(self.home, daily_limit=5)
        with patch.object(ddz_policy, "choose", return_value=0):
            for seed in range(4):
                g = self.start(seed, practice=True)
                self.assertEqual(g["seats"], [seed % 3])
                self.assertEqual(g, self.start(seed, practice=True))
                self.call("resign", dict(id=g["id"]))
            self.assertFalse(self.service.board()["board"])
            g = self.start(4)
        self.assertEqual(g["seats"], [0])
        match = dict(id=g["id"])
        deadline = self.row()["deadline"]
        with patch.object(ddz, "time", return_value=deadline - 1):
            self.assertEqual(self.call("state", match), g)
        self.assertEqual(self.row()["deadline"], deadline)
        with patch.object(ddz, "time", return_value=deadline + 1):
            self.assertEqual(self.call("state", match)["status"], "timeout")
        with self.problem(429):
            self.start(6)
        self.assertIsNone(self.row()["finish_seq"])
        self.assertIsNone(self.row()["net"])
        result = self.service.board()["board"][0]
        self.assertEqual((result["games"], result["forfeits"], result["draws"]), (1, 1, 0))
        self.assertEqual(self.call("withdraw"), dict(withdrawn=True, revoked=False))
        self.assertFalse(self.service.board()["board"])
        self.assertEqual(self.call("state", match)["status"], "timeout")
        with ddz.transaction(self.home, False) as db:
            self.assertEqual(tuple(db.execute("SELECT public,research,training FROM bots").fetchone()), (0, 0, 0))
        self.call("revoke")
        with self.problem(401):
            self.call("state", match)

    def test_isolated_deals_release_integrity_and_public_round_fields(self):
        self.assertTrue((self.home / "ddz.sqlite3").is_file())
        self.assertFalse((self.home / "gd.sqlite3").exists())
        with ddz.transaction(self.home) as db:
            with patch.object(ddz.secrets, "randbits", side_effect=[4, 4, 8]):
                self.assertEqual(ddz.reserve(db, "dev"), 4)
                self.assertEqual(ddz.reserve(db, "gate"), 8)
            for n in range(13):
                db.execute("INSERT INTO rounds(id,status,reason,plan,report) VALUES(?, 'hold', 'manual', 'secret','secret')", (n,))
            version = ddz.current(db)["version"]
            self.assertEqual(ddz.model_for(db, version), ddz_policy.baseline())
            db.execute("UPDATE models SET model='{}'")
            with self.assertRaises(ValueError):
                ddz.model_for(db, version)
        board = self.service.request("GET", "board", "", {})
        self.assertEqual(board["champion"], version)
        self.assertEqual(board["generation"], 0)
        self.assertEqual([r["id"] for r in board["rounds"]], list(range(12, 0, -1)))
        self.assertNotIn("secret", json.dumps(board))

    def test_http_routes_and_registration_limit_without_a_socket(self):
        # Exercise the actual dispatcher with in-memory headers and request bodies.
        handler = object.__new__(arena.Handler)
        handler.server = Mock(origins={"localhost": "http://localhost"})
        handler.server.doudizhu.return_value = self.service
        handler.headers = Message()
        handler.headers["Host"] = "localhost"
        handler.client_address = ("127.0.0.1", 0)
        handler.reply = Mock()
        handler.command = "GET"
        for route, mime in [("", "text/html"), ("ddz.css", "text/css"), ("ddz.js", "text/javascript"),
                            ("guide", "text/plain"), ("bot.py", "text/plain")]:
            handler.path = "/doudizhu/" + route
            handler.dispatch()
            status, content, kind = handler.reply.call_args.args
            self.assertEqual((status, kind), (200, mime))
            self.assertTrue(content)
        handler.path = ddz.API + "/board"
        handler.dispatch()
        self.assertEqual(handler.reply.call_args.args[1], self.service.board())
        handler.command = "POST"
        handler.path = ddz.API + "/register"
        body = b'{"name":"demo","version":"1"}'
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(body))
        handler.rfile = BytesIO(body)
        handler.dispatch()
        handler.server.limit.assert_called_with("127.0.0.1", True)
        self.assertIn("token", handler.reply.call_args.args[1])

    @contextmanager
    def blocked(self, func, *, fail=False):
        """Pause one inference. A second service must still be able to write or recover."""
        entered, release = Event(), Event()

        def pause(view, model):
            if not entered.is_set():
                entered.set()
                if not release.wait(10):
                    raise AssertionError("inference not released")
                if fail:
                    raise ValueError("discarded stale result")
            return 0

        with ThreadPoolExecutor(1) as pool, patch.object(ddz_policy, "choose", pause):
            pending = pool.submit(func)
            try:
                self.assertTrue(entered.wait(3))
                yield pending
            finally:
                release.set()

    def test_pending_opening_recovers_without_exposing_an_ai_turn(self):
        peer = ddz.Arena(self.home)
        with self.blocked(lambda: self.start(2)) as slow:
            row = self.row()
            self.assertIsNone(row["deadline"])
            with self.problem(409):
                self.call("move", dict(id=row["id"], revision=0, index=0), service=peer)
            ready = self.call("start", self.options, service=peer)
            self.assertEqual(ready["turn"]["seat"], 0)
            self.assertEqual(ready["turn"]["bottom"], [])
            deadline = self.row()["deadline"]
        self.assertEqual(slow.result(), ready)
        self.assertEqual(self.row()["deadline"], deadline)

    def test_interruption_and_duplicate_completion_assign_only_one_finish_seq(self):
        class Crash(BaseException):
            pass

        game = self.start()
        move = dict(id=game["id"], revision=0, index=0)
        with patch.object(ddz_policy, "choose", side_effect=Crash), self.assertRaises(Crash):
            self.call("move", move)
        row = self.row()
        self.assertEqual((row["moves"], row["deadline"]), ("[0]", None))
        peer = ddz.Arena(self.home)
        with self.blocked(lambda: self.call("state", dict(id=game["id"])), fail=True) as slow:
            with self.problem(409):
                self.call("move", dict(move, index=1), service=peer)
            done = self.call("move", move, service=peer)
        self.assertEqual(slow.result(), done)
        self.assertTrue(done["result"]["draw"])
        self.assertEqual(self.row()["moves"], "[0,0,0]")
        self.assertEqual(self.row()["finish_seq"], 1)
        self.assertEqual(self.service.board()["board"][0]["games"], 1)

    def test_release_during_inference_preserves_pinned_model_and_pauses_clock(self):
        game = self.start()
        move = dict(id=game["id"], revision=0, index=1)
        with self.blocked(lambda: self.call("move", move)) as slow:
            self.assertIsNone(self.row()["deadline"])
            model = ddz_policy.anchor()
            key = store.digest(model)
            with ddz.transaction(self.home) as db:
                db.execute("INSERT INTO models VALUES(?,?)", (key, arena.encode(model)))
                db.execute("INSERT INTO releases VALUES(1,?,?,'test',0,NULL)", (key, game["champion"]))
            now = ddz.time() + 120
            with patch.object(ddz, "time", return_value=now):
                resumed = self.call("state", dict(id=game["id"]), service=ddz.Arena(self.home))
            self.assertEqual(self.row()["deadline"], now + ddz.STEP)
        self.assertEqual(slow.result(), resumed)
        self.assertEqual(resumed["champion"], game["champion"])
        self.assertEqual(self.service.board()["champion"], key)
        self.assertEqual(self.row()["deadline"], now + ddz.STEP)

    def test_revocation_during_inference_discards_turn(self):
        game = self.start()
        move = dict(id=game["id"], revision=0, index=1)
        with self.blocked(lambda: self.call("move", move)) as slow:
            self.call("revoke", service=ddz.Arena(self.home))
        with self.problem(401):
            slow.result()
        self.assertEqual(self.row()["status"], "resigned")
        self.assertIsNone(self.row()["finish_seq"])
        self.assertFalse(self.service.board()["board"])

    def test_changed_prefix_during_inference_cannot_be_overwritten(self):
        game = self.start()
        move = dict(id=game["id"], revision=0, index=1)
        with self.blocked(lambda: self.call("move", move)) as slow:
            with ddz.transaction(self.home) as db:
                db.execute("UPDATE games SET moves='[2]'")
        with self.problem(409):
            slow.result()
        self.assertEqual(self.row()["moves"], "[2]")

    def test_invalid_platform_choice_does_not_score(self):
        with patch.object(ddz_policy, "choose", return_value=-1):
            game = self.start(2)
        self.assertEqual(game["status"], "platform_error")
        self.assertIsNone(game["turn"])
        self.assertIsNone(self.row()["net"])
        self.assertIsNone(self.row()["finish_seq"])
        self.assertFalse(self.service.board()["board"])


if __name__ == "__main__":
    unittest.main()
