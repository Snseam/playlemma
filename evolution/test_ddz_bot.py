"""Offline checks for the standalone download. No sockets or real credentials."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from . import ddz_arena, ddz_bot


def response(data):
    return BytesIO(json.dumps(data).encode())


class BotTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "player.json"
        self.now = 0
        clock = patch.object(ddz_bot, "time")
        self.addCleanup(clock.stop)
        time = clock.start()
        time.monotonic.side_effect = lambda: self.now
        time.sleep.side_effect = lambda seconds: setattr(self, "now", self.now + seconds)
        opener = patch.object(ddz_bot, "build_opener")
        self.addCleanup(opener.stop)
        self.open = opener.start().return_value.open

    def invoke(self, *args):
        out = StringIO()
        with redirect_stdout(out):
            ddz_bot.main([*args, "--token-file", str(self.path)])
        return out.getvalue()

    def test_cli_private_practice_challenge_withdrawal_and_revocation(self):
        arena = ddz_arena.Arena(self.path.parent)
        calls = []

        def dispatch(request, timeout):
            self.assertGreater(timeout, 0)
            self.assertTrue(request.full_url.startswith("http://127.0.0.1:8787/arena/ddz/v1/"))
            action = request.full_url.rsplit("/", 1)[1]
            auth = request.get_header("Authorization", "")
            self.assertEqual(bool(auth), action not in ("register", "board"))
            calls.append((action, self.now))
            data = arena.request(request.get_method(), action, auth.removeprefix("Bearer "),
                                 json.loads(request.data or b"{}"))
            return response(data)

        self.open.side_effect = dispatch
        with patch.object(ddz_arena.secrets, "randbits", side_effect=[1, 2]):
            out = self.invoke("play", "--games", "2", "--public", "--name", "青竹")
        games = list(map(json.loads, out.splitlines()))
        self.assertEqual(len(games), 2)
        self.assertTrue(all(g["practice"] and g["mode"] == "solo" and g["status"] == "complete"
                            for g in games))
        self.assertTrue(all(t2 - t1 >= .2 for (_, t1), (_, t2) in zip(calls, calls[1:])))
        self.assertEqual(arena.board()["board"], [])
        saved = json.loads(self.path.read_text())
        self.assertNotIn(saved["token"], out)
        self.assertFalse(saved["registration"]["research"] or saved["registration"]["training"])
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(saved["game"], "doudizhu")
        with patch.object(ddz_arena.secrets, "randbits", return_value=3):
            game = json.loads(self.invoke("--challenge", "--mode", "solo"))
        self.assertEqual(game["status"], "complete")
        self.assertFalse(game["practice"])
        client = ddz_bot.Client("http://127.0.0.1:8787", saved["token"])
        board = client.call("board")["board"]
        self.assertEqual(len(board), 1)
        self.assertEqual((board[0]["mode"], board[0]["net"]), ("solo", game["net"]))
        self.assertEqual(sum(action == "register" for action, _ in calls), 1)
        self.invoke("withdraw")
        self.assertTrue(self.path.exists())
        self.assertEqual(client.call("board")["board"], [])
        self.invoke("revoke")
        self.assertFalse(self.path.exists())
        self.assertEqual(arena.board()["board"], [])

    def test_origin_and_credentials_fail_closed(self):
        for bad in ("http://remote.test", "http://localhost.attacker.test", "https://user@host",
                    "https://host/?credential", "https://host/path", "https://host#fragment"):
            with self.assertRaises(ValueError):
                ddz_bot.Client(bad)
        self.open.return_value = response({"token": "private-test-key"})
        self.assertNotIn("private-test-key", self.invoke("register"))
        with self.assertRaises(ValueError):
            self.invoke("play", "--url", "https://other.test")
        with self.assertRaises(ValueError):
            self.invoke("play", "--public")
        saved = json.loads(self.path.read_text())
        self.path.write_text(json.dumps(dict(saved, game="guandan")))
        with self.assertRaises(ValueError):
            self.invoke("play")
        self.path.write_text(json.dumps(saved))
        if os.name == "posix":
            self.path.chmod(0o644)
            with self.assertRaises(ValueError):
                self.invoke("play")
            self.path.chmod(0o600)
            self.path.rename(self.path.with_suffix(".saved"))
            self.path.symlink_to(self.path.with_suffix(".saved"))
            with self.assertRaises(ValueError):
                self.invoke("play")
        self.assertEqual(self.open.call_count, 1)

    def test_default_registration_and_invalid_policy_stay_private(self):
        self.open.return_value = response({"token": "private-test-key"})
        self.invoke("register")
        data = json.loads(self.open.call_args.args[0].data)
        self.assertFalse(data["public"] or data["research"] or data["training"])
        self.open.return_value = response(dict(id="m", status="active", revision=0,
                                               turn={"actions": [{"index": 1}]}))
        client = ddz_bot.Client("http://[::1]:8787", "private-test-key")
        with self.assertRaises(ValueError):
            client.play(mode="team")
        with self.assertRaises(ValueError):
            client.play(policy=lambda turn: True)  # bool compares equal to 1 but is not a legal index
        self.assertTrue(json.loads(self.open.call_args.args[0].data)["practice"])
        self.assertEqual(self.open.call_count, 2)

    def test_move_timeout_checks_revision_before_resubmitting(self):
        active = dict(id="m", status="active", revision=8, turn={"actions": [{"index": 7}]})
        finished = dict(id="m", status="complete", revision=12)
        for retry in (False, True):
            self.open.reset_mock()
            self.open.side_effect = [response(active), TimeoutError(),
                                     response(active if retry else finished), response(finished)]
            client = ddz_bot.Client("https://example.test", "key")
            self.assertEqual(client.play(policy=lambda turn: 7), finished)
            requests = [call.args[0] for call in self.open.call_args_list]
            self.assertEqual([r.full_url.split("/")[-1] for r in requests],
                             ["start", "move", "state"] + (["move"] if retry else []))
            self.assertEqual(json.loads(requests[1].data), {"id":"m", "revision":8, "index":7})
            if retry:
                self.assertEqual(requests[1].data, requests[3].data)

    def test_limited_requests_and_uncertain_start(self):
        client = ddz_bot.Client("https://example.test", "private-test-key")
        limited = HTTPError("", 429, "", {"Retry-After":"3"}, response({"error":"稍后再试"}))
        self.open.side_effect = [limited, response({"status":"timeout"}), TimeoutError(),
                                 HTTPError("", 401, "", {}, response({"error":"private-test-key"}))]
        self.assertEqual(client.call("state", {"id":"m"})["status"], "timeout")
        self.assertGreaterEqual(self.now, 3)
        with self.assertRaises(ddz_bot.UncertainReply):
            client.play()
        self.assertEqual(self.open.call_count, 3)
        with self.assertRaises(RuntimeError) as result:
            client.call("revoke", {})
        self.assertNotIn("private-test-key", str(result.exception))
        self.open.side_effect = HTTPError("", 429, "", {"Retry-After":"60"}, response({"error":"已达限额"}))
        with self.assertRaisesRegex(RuntimeError, "已达限额.*60"):
            client.play()
        self.assertEqual(self.open.call_count, 5)


    def test_bid_index_is_not_the_score_and_never_undercalls(self):
        # Score 1 is no longer available. The bid of 2 now has index 1.
        actions = [dict(kind="bid", rank=r, index=i) for i, r in enumerate([0, 2, 3])]
        self.assertEqual(ddz_bot.choose(dict(hand=["2", "2", "大王"], actions=actions)), 1)
        self.assertEqual(ddz_bot.choose(dict(hand=["2", "大王"], actions=actions)), 0)

    def test_conflict_reconciles_state_and_does_not_replay_a_changed_turn(self):
        active = dict(id="m", status="active", revision=2, turn={"actions": [{"index": 0}]})
        finished = dict(id="m", status="complete", revision=3)
        self.open.side_effect = [response(active), HTTPError("", 409, "", {}, response({})),
                                 response(finished)]
        client = ddz_bot.Client("https://example.test", "key")
        self.assertEqual(client.play(policy=lambda turn: 0), finished)
        self.assertEqual([c.args[0].full_url.split("/")[-1] for c in self.open.call_args_list],
                         ["start", "move", "state"])
        self.assertEqual(json.loads(self.open.call_args_list[0].args[0].data),
                         dict(game="doudizhu", rules="DDZ54-call-v1", mode="solo", practice=True))
