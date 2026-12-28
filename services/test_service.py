"""Exercise the same game contract as the CLI and the web client."""
import concurrent.futures
from contextlib import redirect_stderr
from http.client import HTTPConnection
from http.cookies import SimpleCookie
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from adapters import pp45
from .app import App, GAMES, Problem, encode
from .server import LocalHTTPServer, MAX_REQUESTS


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.app = App(GAMES, "full", self.folder)

    def test_three_complete_games_reload_and_review(self):
        for k in GAMES:
            with self.subTest(game=k), patch("services.app.secrets.randbits", return_value=873000001):
                game = self.app.games[k]
                match = self.app.request("one", "start", dict(game=k))
                step = 0
                actions = []
                first = match
                while not match["result"]:
                    args = dict(game=k, id=match["id"], revision=match["revision"])
                    i = self.app.request("one", "choose", args)["choice"]
                    if k == "doudizhu" and not match["view"]["public_cards"]:
                        i = len(match["actions"]) - 1
                    actions.append(i)
                    move = dict(args, index=i)
                    match = self.app.request("one", "play", move)
                    self.assertEqual(match, self.app.request("one", "play", move))
                    step += 1
                    self.assertLess(step, 150)
                self.assertFalse(match["actions"])
                self.assertEqual(sum(match["result"]["scores"]), 0)
                if k == "doudizhu":
                    self.assertEqual(len(match["view"]["public_cards"]), 3)
                if k == "guandan":
                    self.assertTrue(match["can_continue"])
                    follow = dict(game=k, previous=match["id"])
                    new = self.app.request("one", "start", follow)
                    self.assertNotEqual(new["id"], match["id"])
                    self.assertIn("打", new["view"]["prompt"])
                    self.assertEqual(new["seat"], match["seat"])
                    restored = App([k], "full", self.folder)
                    self.assertEqual(new, restored.request("one", "start", follow))
                    with self.assertRaises(Problem):
                        restored.request("two", "start", follow)
                self.assertEqual(len(actions), len(match["decisions"]))
                after = App([k], "full", self.folder)
                self.assertEqual(after.request("one", "state", args), match)
                self.assertEqual(after.request("two", "history", args)["matches"], [])
                with self.assertRaises(Problem):
                    after.request("two", "state", args)
                for j,d in enumerate(match["decisions"]):
                    review = after.request("one", "review", dict(args, step=d["step"]))
                    before = review["position"]
                    self.assertEqual(before["revision"], d["step"])
                    self.assertEqual(before["view"]["history"], match["view"]["history"][:d["step"]])
                    if j == 0:
                        self.assertEqual(before, first)
                    self.assertEqual(review["selected"], actions[j])
                    self.assertIn(actions[j], [row["index"] for row in review["report"]["actions"]])
                private = next(i for i, h in enumerate(match["view"]["history"]) if h["seat"] != match["seat"])
                with self.assertRaises(Problem):
                    after.request("one", "review", dict(args, step=private))
                self.assertEqual(game.info()["seats"], len(match["view"]["counts"]))
                for key in ("seed", "hands", "deck", "bottom"):
                    self.assertNotIn(f'"{key}":', encode(first))

    def test_opening_includes_unranked_action_without_changing_other_estimates(self):
        state = pp45.new_game(873000001)
        report = pp45.analyze(state, "net")
        base = {a["index"]: a for a in report["actions"]}
        extra = next(i for i in range(len(pp45.actions(state))) if i not in base)
        plus = pp45.analyze(state, "net", extra)
        self.assertEqual(set(base) | {extra}, {a["index"] for a in plus["actions"]})
        for row in plus["actions"]:
            if row["index"] != extra:
                self.assertEqual(row, base[row["index"]])
        for value in (-1, True, 1000000):
            with self.assertRaises(ValueError):
                pp45.analyze(state, "win", value)

    def test_mixed_pp45_sessions_match_serial_inference(self):
        with patch("services.app.secrets.randbits", return_value=873000001):
            jobs = []
            for profile in pp45.info()["profiles"]:
                m = self.app.request(profile, "start", dict(game="pp45", profile=profile))
                jobs.append((profile, dict(game="pp45", id=m["id"], revision=m["revision"])))

        def choose(job):
            return self.app.request(job[0], "choose", job[1])

        expected = [choose(job) for job in jobs]
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            self.assertEqual(list(pool.map(choose, jobs + jobs[::-1])), expected + expected[::-1])

    def test_smoke_profiles_play_and_grade_without_student_records(self):
        for mode in ("academy", "engine", "full"):
            app = App(GAMES, mode, self.folder)
            result = app.smoke()
            self.assertEqual(set(result["games"]), set(GAMES))
            for row in result["games"].values():
                self.assertEqual(row.get("decisions", 0) > 0, mode != "academy")
                self.assertEqual(row.get("lessons", 0) > 0, mode != "engine")
        db = sqlite3.connect(self.app.db)
        self.addCleanup(db.close)
        for table in ("matches", "rounds", "attempts"):
            self.assertEqual(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone(), (0,))

    def test_race_stale_move_and_invalid_indices(self):
        with patch("services.app.secrets.randbits", return_value=873000001):
            s = self.app.request("a", "start", dict(game="pp45"))
        args = dict(game="pp45", id=s["id"], revision=s["revision"])
        for bad in (None, False, "1", -1, len(s["actions"])):
            with self.assertRaises(Problem):
                self.app.request("a", "play", dict(args, index=bad))
        def submit(i):
            try:
                return self.app.request("a", "play", dict(args, index=i))["revision"]
            except Problem as e:
                return e.status
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(submit, [0,1]))
        self.assertEqual(results.count(409), 1)
        self.assertEqual(len(self.app.request("a","state",args)["decisions"]), 1)

    def test_lessons_do_not_leak_and_attempts_remain_private(self):
        teaching = App(GAMES, "academy", self.folder)
        for k in GAMES:
            lesson = teaching.request("a", "lessons", dict(game=k))
            self.assertFalse(lesson["progress"])
            for q in lesson["lessons"]:
                self.assertFalse({"correct","explanation","best_indices","seed","answers"} & q.keys())
                self.assertGreater(len(q["options"]), 1)
            qid = lesson["lessons"][0]["id"]
            args = dict(game=k, lesson=qid, index=0, reason="保留大牌")
            feedback = teaching.request("a", "grade", args)
            self.assertTrue(feedback["explanation"])
            self.assertEqual(self.app.request("a","lessons",args)["progress"][qid]["reason"], "保留大牌")
            self.assertFalse(self.app.request("b","lessons",args)["progress"])
            with self.assertRaises(Problem):
                teaching.request("a","start",args)
            with self.assertRaises(Problem):
                App([k],"engine",self.folder).request("a","lessons",args)
        first = pp45.lessons()[0]
        self.assertTrue(pp45.grade(first["id"], 5, "net")["correct"])
        self.assertFalse(pp45.grade(first["id"], 5, "win")["correct"])
        tied = pp45.lessons()[1]
        best = pp45.grade(tied["id"], 0)["best_indices"]
        self.assertGreater(len(best),1)
        self.assertTrue(all(pp45.grade(tied["id"], i)["correct"] for i in best))

    def test_real_http_session_static_assets_and_smoke(self):
        server = LocalHTTPServer(("127.0.0.1", 0), self.app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        def request(path, data=None, cookie="", origin=""):
            conn = HTTPConnection(*server.server_address, timeout=25)
            try:
                conn.request("GET" if data is None else "POST", path,
                             encode(data).encode() if data is not None else None,
                             {"Content-Type":"application/json", "Cookie":cookie, "Origin":origin})
                response = conn.getresponse()
                return response.status, response.read(), response.getheader("Set-Cookie")
            finally:
                conn.close()
        for path in ("/", "/style.css", "/app.js", "/prof.svg", "/healthz", "/api/catalog"):
            self.assertEqual(request(path)[0], 200)
        self.assertNotIn("proxy", json.loads(request("/api/catalog")[1]))
        self.assertEqual(request("/academy/pp45/data/answers.jsonl")[0], 404)
        self.assertTrue(json.loads(request("/api/smoke")[1])["ok"])
        status, body, cookie = request("/api/start", {"game":"pp45"})
        self.assertEqual(status, 200)
        self.assertTrue(cookie.startswith("playlemma="))
        self.assertEqual(SimpleCookie(cookie)["playlemma"]["path"], "/")
        self.assertFalse(SimpleCookie(cookie)["playlemma"]["secure"])
        args = dict(game="pp45",id=json.loads(body)["id"])
        self.assertEqual(request("/api/state", args)[0], 404)
        self.assertEqual(request("/api/state", args, cookie.split(";")[0])[0], 200)
        self.assertEqual(request("/api/start", args, origin="https://example.org")[0], 403)
        self.assertEqual(request("/api/start", {"game":"bad"})[0], 404)


class ProxyTests(unittest.TestCase):
    host = "192.0.2.10:8443"
    origin = "https://" + host

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.start_server()

    def start_server(self):
        self.app = App(GAMES, "full", self.folder)
        self.server = LocalHTTPServer(("127.0.0.1", 0), self.app, origin=self.origin)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def request(self, path, data=None, **headers):
        headers.setdefault("Host", self.host)
        body = None
        if data is not None:
            headers.setdefault("Origin", self.origin)
            headers.setdefault("Content-Type", "application/json")
            body = data if isinstance(data, bytes) else encode(data).encode()
        connection = HTTPConnection(*self.server.server_address, timeout=10)
        try:
            connection.request("GET" if body is None else "POST", path, body,
                               {k: v for k, v in headers.items() if v is not None})
            response = connection.getresponse()
            return response.status, response.read(), response.getheader("Set-Cookie")
        finally:
            connection.close()

    def test_only_configured_origin_and_loopback_binding(self):
        for origin in ("http://" + self.host, self.origin + "/", "https://192.0.2.10:443",
                       "https://192.0.2.256:8443", "https://example.org:8443"):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                LocalHTTPServer(("127.0.0.1", 0), self.app, origin=origin)
        with self.assertRaises(ValueError):
            LocalHTTPServer(("0.0.0.0", 0), self.app, origin=self.origin)
        self.assertEqual(self.request("/healthz")[0], 200)
        self.assertEqual(self.request("/healthz", Host="127.0.0.1:8765")[0], 403)
        self.assertEqual(self.request("/", Host="192.0.2.10", **{"X-Forwarded-Host": self.host})[0], 403)
        self.assertEqual(self.request("/", Origin=self.origin)[0], 200)
        self.assertEqual(self.request("/", Origin="http://" + self.host)[0], 403)
        for origin in (None, "", "null", self.origin + "/", "http://" + self.host, "https://192.0.2.10"):
            with self.subTest(origin=origin):
                status, _, cookie = self.request("/api/start", {"game": "doudizhu"}, Origin=origin)
                self.assertEqual(status, 403)
                self.assertIsNone(cookie)

    def test_proxy_assets_catalog_and_no_smoke_or_private_logs(self):
        logs = io.StringIO()
        with redirect_stderr(logs):
            status, html, _ = self.request("/?game=guandan")
            self.assertEqual(status, 200)
            for name in ("style.css", "prof.svg", "app.js"):
                self.assertIn(f'"./{name}"'.encode(), html)
                self.assertEqual(self.request("/" + name)[0], 200)
            self.assertIsNone(self.request("/", **{"Sec-Fetch-Site": "cross-site"})[2])
            catalog = json.loads(self.request("/api/catalog")[1])
            self.assertTrue(catalog["proxy"])
            self.assertEqual([g["id"] for g in catalog["games"]], list(GAMES))
            with patch.object(self.app, "smoke") as smoke:
                self.assertEqual(self.request("/api/smoke")[0], 404)
                smoke.assert_not_called()
            with patch.object(self.app, "catalog", side_effect=RuntimeError("private detail")):
                status, body, _ = self.request("/api/catalog?private=query")
                self.assertEqual(status, 500)
                self.assertNotIn(b"private", body)
        self.assertEqual(logs.getvalue(), "")

    def test_three_tables_play_review_and_practice_over_http(self):
        cookie = self.request("/api/catalog")[2].split(";")[0]

        def post(route, **fields):
            status, body, renewal = self.request("/api/" + route, fields, Cookie=cookie)
            self.assertEqual(status, 200)
            self.assertIsNone(renewal)
            return json.loads(body)

        for key in GAMES:
            with self.subTest(game=key), patch("services.app.secrets.randbits", return_value=873000001):
                match = post("start", game=key)
                turn = dict(game=key, id=match["id"], revision=match["revision"])
                choice = post("choose", **turn)["choice"]
                played = post("play", index=choice, **turn)
                self.assertGreater(played["revision"], match["revision"])
                review = post("review", game=key, id=match["id"], step=match["revision"])
                self.assertEqual((review["position"], review["selected"]), (match, choice))
                lesson = post("lessons", game=key)["lessons"][0]["id"]
                self.assertTrue(post("grade", game=key, lesson=lesson, index=0)["explanation"])
                self.assertEqual(post("lessons", game=key)["progress"][lesson]["attempts"], 1)

    def test_signed_cookie_survives_restart_and_isolates_records(self):
        cookie = self.request("/")[2]
        jar = SimpleCookie(cookie)
        name = "__Secure-playlemma-play"
        self.assertEqual(list(jar), [name])
        item = jar[name]
        self.assertEqual((item["path"], item["samesite"], item["domain"]), ("/play/", "Strict", ""))
        self.assertTrue(item["secure"] and item["httponly"])
        self.assertEqual((self.folder / ".play-session.key").stat().st_mode & 0o777, 0o600)
        signed = cookie.split(";")[0]
        game = {"game": "doudizhu"}
        status, body, renewal = self.request("/api/start", game, Cookie=signed)
        self.assertEqual(status, 200)
        self.assertIsNone(renewal)
        match = json.loads(body)
        lesson = json.loads(self.request("/api/lessons", game, Cookie=signed)[1])["lessons"][0]["id"]
        grade = dict(game, lesson=lesson, index=0, reason="保留大牌")
        self.assertEqual(self.request("/api/grade", grade, Cookie=signed)[0], 200)
        self.server.shutdown()
        self.server.server_close()
        self.start_server()
        status, body, renewal = self.request("/api/state", dict(game, id=match["id"]), Cookie=signed)
        self.assertEqual((status, json.loads(body), renewal), (200, match, None))
        progress = json.loads(self.request("/api/lessons", game, Cookie=signed)[1])["progress"]
        self.assertEqual(progress[lesson]["reason"], grade["reason"])
        unsigned = signed.partition(".")[0]
        changed = signed[:-1] + ("0" if signed[-1] != "0" else "1")
        for other in ("", unsigned, changed, "playlemma=" + item.value[:64]):
            status, body, replacement = self.request("/api/history", game, Cookie=other)
            self.assertEqual((status, json.loads(body)["matches"]), (200, []))
            self.assertTrue(replacement.startswith(name + "="))
            other_cookie = replacement.split(";")[0]
            self.assertNotIn(other_cookie, (signed, other))
            self.assertEqual(self.request("/api/state", dict(game, id=match["id"]), Cookie=other_cookie)[0], 404)
            self.assertFalse(json.loads(self.request("/api/lessons", game, Cookie=other_cookie)[1])["progress"])

    def test_request_size_and_bounded_workers(self):
        for _ in range(MAX_REQUESTS):
            self.assertTrue(self.server.capacity.acquire(blocking=False))
        try:
            self.assertEqual(self.request("/healthz")[0], 503)
        finally:
            for _ in range(MAX_REQUESTS):
                self.server.capacity.release()
        body = b'{"game":"pp45"}'.ljust(16384)
        self.assertEqual(self.request("/api/history", body)[0], 200)
        self.assertEqual(self.request("/api/history", body + b" ")[0], 413)
        self.assertEqual(self.request("/api/history", body, **{"Content-Type": "text/plain"})[0], 415)
