"""Concurrent GD108 clients against a temporary SQLite ledger and the loopback HTTP server."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from . import arena, gd_arena as gd, gd_bot, gd_policy, store


class Concurrency(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "guandan"
        self.service = gd.Arena(self.home)
        self.peer = gd.Arena(self.home)
        self.pool = self.enterContext(ThreadPoolExecutor(4))
        self.token, self.other = [
            self.service.request("POST", "register", "", dict(name=name, version="v1", public=True))[
                "token"
            ]
            for name in ("first", "other")
        ]
        self.options = dict(game="guandan", rules=gd.RULES, mode="team", practice=False)

    def call(self, path, data, service=None, token=None):
        return (service or self.service).request("POST", path, token or self.token, data)

    def start(self, seed=3):
        # Seed 3 opens at seat 0. Seed 0 opens at seat 1.
        with patch.object(gd.secrets, "randbits", return_value=seed):
            return self.call("start", self.options)

    def row(self):
        with gd.transaction(self.home, False) as db:
            return db.execute("SELECT * FROM games ORDER BY seq DESC LIMIT 1").fetchone()

    def assert_projection(self, game):
        row = self.row()
        moves = json.loads(row["moves"])
        state = gd.replay(row["seed"], row["level"], moves)
        self.assertEqual(game["revision"], len(moves))
        self.assertIn(state.turn, game["seats"])
        self.assertEqual(game["turn"], gd.frame(state.observe()))
        self.assertNotIn("seed", game)

    @contextmanager
    def blocked(self, module, name, request, *, fail=False):
        """Stop the first worker at an exact boundary. Other requests can still progress."""
        entered, release = Event(), Event()
        original = getattr(module, name)

        def wait_once(*args, **kwargs):
            if not entered.is_set():
                entered.set()
                if not release.wait(12):
                    raise AssertionError("worker was not released")
                if fail:
                    raise RuntimeError("stale inference failed")
            return original(*args, **kwargs)

        with patch.object(module, name, wait_once):
            future = self.pool.submit(request)
            try:
                self.assertTrue(entered.wait(4), f"did not reach {name}")
                yield future
            finally:
                release.set()

    def race(self, *args):
        return self.pool.submit(self.call, *args).result(timeout=3)

    def test_http_other_credential_writes_during_inference(self):
        with arena.Server(self.home.parent) as server:
            thread = Thread(target=server.serve_forever, args=(0.05,))
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                first, other = gd_bot.Client(url, self.token), gd_bot.Client(url, self.other)
                with patch.object(gd.secrets, "randbits", return_value=0), self.blocked(
                    gd_policy, "choose", lambda: first.call("start", self.options)
                ) as opening:
                    result = self.pool.submit(other.call, "revoke", {}).result(timeout=3)
                    self.assertTrue(result["revoked"])
                    with gd.transaction(self.home, False) as db:
                        self.assertEqual(db.execute("SELECT sum(revoked) FROM bots").fetchone()[0], 1)
                    self.assertFalse(opening.done())
                self.assert_projection(opening.result(4))
            finally:
                server.shutdown()
                thread.join(3)

    def test_opening_is_recoverable_never_projects_a_platform_seat(self):
        with self.blocked(gd_policy, "choose", lambda: self.start(0)) as first:
            mid = self.row()["id"]
            with self.assertRaises(arena.Problem) as conflict:
                self.race("start", dict(self.options, mode="solo"), self.peer)
            self.assertEqual(conflict.exception.code, 409)
            with self.assertRaises(arena.Problem) as early:
                self.race("move", dict(id=mid, revision=0, index=0), self.peer)
            self.assertEqual(early.exception.code, 409)
            resumed = self.race("start", self.options, self.peer)
            self.assertEqual(resumed["id"], mid)
            self.assert_projection(resumed)
            self.assertEqual(self.race("state", dict(id=mid)), resumed)
            deadline = self.row()["deadline"]
        self.assertEqual(first.result(4), resumed)
        self.assertEqual(self.row()["deadline"], deadline)
        with gd.transaction(self.home, False) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM games").fetchone()[0], 1)

    def test_concurrent_identical_and_conflicting_moves_during_replay(self):
        for index in (0, 1):
            with self.subTest(index=index):
                game = self.start(3 if not index else 0)
                move = dict(id=game["id"], revision=game["revision"], index=0)
                with self.blocked(gd, "replay", lambda: self.call("move", move, self.peer)) as slow:
                    winner = self.race("move", dict(move, index=index))
                if index:
                    with self.assertRaises(arena.Problem) as conflict:
                        slow.result(4)
                    self.assertEqual(conflict.exception.code, 409)
                else:
                    self.assertEqual(slow.result(4), winner)
                self.assertEqual(self.row()["last_index"], index)
                self.assertEqual(json.loads(self.row()["moves"])[move["revision"]], index)
                self.assert_projection(winner)
                self.call("resign", dict(id=game["id"]))

    def test_slow_response_rechecked_after_resign_or_revocation(self):
        for action in ("resign", "revoke"):
            with self.subTest(action=action):
                game = self.start(3 if action == "resign" else 0)
                match = dict(id=game["id"])
                with self.blocked(gd, "frame", lambda: self.call("state", match)) as read:
                    self.race(action, match if action == "resign" else {}, self.peer)
                if action == "resign":
                    response = read.result(4)
                    self.assertEqual(response["status"], "resigned")
                    self.assertIsNone(response["turn"])
                else:
                    with self.assertRaises(arena.Problem) as revoked:
                        read.result(4)
                    self.assertEqual(revoked.exception.code, 401)
                self.assertEqual(self.row()["status"], "resigned")

    def test_lost_reply_during_move_and_stale_platform_failure(self):
        game = self.start()
        move = dict(id=game["id"], revision=game["revision"], index=0)
        with self.blocked(gd_policy, "choose", lambda: self.call("move", move), fail=True) as slow:
            # The client sent the move in time. Time spent on the AI is not its next turn.
            now = gd.time() + 2 * gd.STEP
            with patch.object(gd, "time", return_value=now):
                with self.assertRaises(arena.Problem) as conflict:
                    self.race("move", dict(move, index=1), self.peer)
                self.assertEqual(conflict.exception.code, 409)
                recovered = self.race("state", dict(id=game["id"]), gd.Arena(self.home))
                self.assert_projection(recovered)
                self.assertEqual(self.race("move", move, self.peer), recovered)
                self.assertEqual(self.row()["deadline"], now + gd.STEP)
        self.assertEqual(slow.result(4), recovered)
        self.assertEqual(self.row()["deadline"], now + gd.STEP)
        self.assertEqual(self.row()["status"], "active")

    def test_interrupted_opening_and_move_survive_restart_and_withdrawal(self):
        class Interrupted(BaseException):
            pass

        with patch.object(gd_policy, "choose", side_effect=Interrupted), self.assertRaises(Interrupted):
            self.start(0)
        mid = self.row()["id"]
        resumed = self.call("start", self.options, gd.Arena(self.home))
        self.assertEqual(resumed["id"], mid)
        self.assert_projection(resumed)
        move = dict(id=mid, revision=resumed["revision"], index=0)
        with patch.object(gd_policy, "choose", side_effect=Interrupted), self.assertRaises(Interrupted):
            self.call("move", move)
        self.assertIsNone(self.row()["deadline"])
        self.assertEqual(self.call("withdraw", {}), dict(withdrawn=True, revoked=False))
        recovered = self.call("state", dict(id=mid), gd.Arena(self.home))
        self.assert_projection(recovered)
        self.assertEqual(self.call("move", move), recovered)
        self.call("resign", dict(id=mid))
        self.assertFalse(self.service.board()["board"])

    def test_resign_and_revoke_win_against_inflight_ai(self):
        for action in ("resign", "revoke"):
            with self.subTest(action=action):
                game = self.start(3 if action == "resign" else 0)
                move = dict(id=game["id"], revision=game["revision"], index=0)
                with self.blocked(gd_policy, "choose", lambda: self.call("move", move)) as slow:
                    result = self.race(action, dict(id=game["id"]) if action == "resign" else {})
                    closed = dict(self.row())
                if action == "resign":
                    self.assertEqual(slow.result(4), result)
                    self.assertIsNone(result["turn"])
                else:
                    with self.assertRaises(arena.Problem) as revoked:
                        slow.result(4)
                    self.assertEqual(revoked.exception.code, 401)
                self.assertEqual(dict(self.row()), closed)
                self.assertEqual((closed["status"], closed["net"]), ("resigned", -3))
                self.assertIsNone(closed["finish_seq"])

    def test_timeout_while_replaying_cannot_be_overwritten(self):
        game = self.start()
        move = dict(id=game["id"], revision=game["revision"], index=0)
        with self.blocked(gd, "replay", lambda: self.call("move", move, self.peer)) as slow:
            with patch.object(gd, "time", return_value=self.row()["deadline"] + 1):
                expired = self.race("state", dict(id=game["id"]))
        self.assertEqual(slow.result(4), expired)
        self.assertEqual(expired["status"], "timeout")
        self.assertIsNone(expired["turn"])
        self.assertEqual(self.row()["moves"], "[]")
        self.assertEqual(self.row()["net"], -3)

    def test_abandoned_opening_releases_the_table_without_a_player_timeout(self):
        with self.blocked(gd_policy, "choose", lambda: self.start(0)) as opening:
            pending = self.row()
            with patch.object(gd, "time", return_value=pending["created"] + gd.DAY + 1):
                closed = self.race("state", dict(id=pending["id"]), self.peer)
        self.assertEqual(opening.result(4), closed)
        self.assertEqual(closed["status"], "platform_error")
        self.assertIsNone(closed["turn"])
        self.assertIsNone(self.row()["net"])
        self.assertFalse(self.service.board()["board"])

    def test_release_during_inference_pins_old_game_and_rejects_repin(self):
        game = self.start()
        move = dict(id=game["id"], revision=game["revision"], index=0)
        model = gd_policy.challenger(True)
        version = store.digest(model)
        with self.blocked(gd_policy, "choose", lambda: self.call("move", move)) as slow:
            with gd.transaction(self.home) as db:
                db.execute("INSERT INTO models VALUES(?,?)", (version, arena.encode(model)))
                db.execute(
                    "INSERT INTO releases VALUES(1,?,?,'test',0,NULL)", (version, game["champion"])
                )
        pinned = slow.result(4)
        self.assertEqual(pinned["champion"], game["champion"])
        self.assertNotEqual(pinned["champion"], self.service.board()["champion"])
        move["revision"] = pinned["revision"]
        with self.blocked(gd_policy, "choose", lambda: self.call("move", move)) as stale:
            with gd.transaction(self.home) as db:
                db.execute("UPDATE games SET generation=1")
            changed = dict(self.row())
        with self.assertRaises(arena.Problem) as conflict:
            stale.result(4)
        self.assertEqual(conflict.exception.code, 409)
        self.assertEqual(dict(self.row()), changed)

    def test_changed_owner_or_same_length_trace_discards_ai_work(self):
        game = self.start()
        move = dict(id=game["id"], revision=game["revision"], index=0)
        for change, code in (("moves='[1]'", 409), ("owner=(SELECT max(id) FROM bots)", 404)):
            with self.subTest(change=change):
                with self.blocked(gd_policy, "choose", lambda: self.call("move", move)) as slow:
                    with gd.transaction(self.home) as db:
                        db.execute("UPDATE games SET " + change)
                    changed = dict(self.row())
                with self.assertRaises(arena.Problem) as failure:
                    slow.result(4)
                self.assertEqual(failure.exception.code, code)
                self.assertEqual(dict(self.row()), changed)
                if code == 409:
                    with gd.transaction(self.home) as db:
                        db.execute("UPDATE games SET moves='[0]'")

    def test_concurrent_recovery_completes_and_ranks_only_once(self):
        game = self.start()
        state = gd.deal(3)
        moves = []
        while state.turn is not None:
            if state.turn in game["seats"]:
                last = len(moves)
            moves.append(0)
            state = state.play(0)
        # An existing game from the last client turn, opened by a cold process.
        with gd.transaction(self.home) as db:
            db.execute("UPDATE games SET moves=?", (arena.encode(moves[:last]),))
        move = dict(id=game["id"], revision=last, index=0)
        with patch.object(gd_policy, "choose", return_value=0), self.blocked(
            gd.Arena, "_advance", lambda: self.call("move", move)
        ) as slow:
            done = self.race("move", move, self.peer)
        self.assertEqual(slow.result(4), done)
        self.assertEqual(done["status"], "complete")
        self.assertIsNone(done["turn"])
        self.assertEqual(done["result"]["scores"], list(state.scores))
        self.assertEqual(self.row()["finish_seq"], 1)
        self.assertEqual(json.loads(self.row()["moves"]), moves)
        self.assertEqual(self.service.board()["board"][0]["games"], 1)

    def test_platform_error_is_terminal_and_cannot_be_replaced_by_a_late_success(self):
        game = self.start()
        move = dict(id=game["id"], revision=game["revision"], index=0)
        with self.blocked(gd_policy, "choose", lambda: self.call("move", move)) as slow:
            with patch.object(gd_policy, "choose", return_value=-1):
                failed = self.race("move", move, self.peer)
        self.assertEqual(slow.result(4), failed)
        self.assertEqual(failed["status"], "platform_error")
        self.assertIsNone(failed["turn"])
        self.assertIsNone(self.row()["net"])
        self.assertIsNone(self.row()["finish_seq"])
        self.assertFalse(self.service.board()["board"])


if __name__ == "__main__":
    unittest.main()
