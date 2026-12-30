"""Exercise the same game contract as the CLI and the web client."""
import concurrent.futures
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from adapters import pp45
from .app import App, GAMES, Problem, encode
from .server import Handler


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

    def test_pp45_payoff_profile_is_opt_in(self):
        from engines.pp45 import p8
        from v12 import deep
        from pp45.player import View

        state = pp45.new_game(9310000000)
        view = View.from_state(state)
        self.assertEqual(pp45.info()["profiles"][0], "standard")
        self.assertIn("p8", pp45.info()["profile_names"])
        original = deep.choose(view)
        with patch.object(p8, "choose", wraps=p8.choose) as actor:
            self.assertIn(pp45.choose(state, "p8"), range(len(view.actions)))
            actor.assert_called_once_with(view)
            self.assertEqual(pp45.choose(state, "standard"), original)
            self.assertEqual(actor.call_count, 1)
        with self.assertRaises(ValueError):
            p8.payoff.read("p5.bin", "0" * 64)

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
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = self.app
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
        self.assertEqual(request("/academy/pp45/data/answers.jsonl")[0], 404)
        self.assertTrue(json.loads(request("/api/smoke")[1])["ok"])
        status, body, cookie = request("/api/start", {"game":"pp45"})
        self.assertEqual(status, 200)
        args = dict(game="pp45",id=json.loads(body)["id"])
        self.assertEqual(request("/api/state", args)[0], 404)
        self.assertEqual(request("/api/state", args, cookie.split(";")[0])[0], 200)
        self.assertEqual(request("/api/start", args, origin="https://example.org")[0], 403)
        self.assertEqual(request("/api/start", {"game":"bad"})[0], 404)
