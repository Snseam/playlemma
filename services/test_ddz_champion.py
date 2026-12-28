"""DDZ54 promotions affect new standard tables, including calls before the first play."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from adapters import doudizhu
from evolution import ddz_policy, store
from projects.doudizhu.rules import VERSION, View
from .app import App, Problem


def snapshot(model):
    return dict(rules=VERSION, version=store.digest(model), model=model)


class DDZChampionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "ddz.json"
        self.a = snapshot(ddz_policy.baseline())
        other = ddz_policy.baseline()
        other["weights"][0] = 20.  # Change the bid on the same deal.
        self.b = snapshot(other)
        for p in (patch.dict(os.environ, PLAYLEMMA_DDZ_CHAMPION=str(self.path)),
                  patch("services.app.secrets.randbits", return_value=9)):
            p.start()
            self.addCleanup(p.stop)
        self.restart()

    def restart(self):
        self.app = App(["doudizhu"], "full", self.folder)
        self.app.release = dict(components={"doudizhu": "ddz-component"})

    def catalog(self):
        return self.app.catalog()["games"][0]

    def request(self, route, **fields):
        result = self.app.request("student", route, dict(game="doudizhu", **fields))
        self.assertNotIn('"weights"', json.dumps(result))
        return result

    def test_promote_rollback_restart_and_finish_with_original_policy(self):
        store.save(self.path, self.a)
        first = self.request("start", model=self.b["model"], policy_version=self.b["version"])
        self.assertEqual(first["policy_version"], self.a["version"])
        self.assertIn(self.a["version"][:12], first["view"]["prompt"])
        store.save(self.path, self.b)
        self.assertEqual(self.catalog()["policy_version"], self.b["version"])
        second = self.request("start")
        self.assertEqual(second["policy_version"], self.b["version"])
        store.save(self.path, self.a)
        self.assertEqual(self.request("start")["policy_version"], self.a["version"])
        self.path.unlink()
        del os.environ["PLAYLEMMA_DDZ_CHAMPION"]
        self.restart()
        self.assertEqual(self.catalog()["policy_status"], "baseline")
        self.assertEqual(self.request("state", id=first["id"]), first)
        history = {r["id"]: r["policy_version"] for r in self.request("history")["matches"]}
        for match in (first, second):
            self.assertEqual(history[match["id"]], match["policy_version"])
        self.assertEqual(self.request("choose", id=second["id"], revision=0)["choice"], 2)

        match = first
        with patch.object(ddz_policy, "choose", wraps=ddz_policy.choose) as decide:
            while not match["result"]:
                args = dict(id=match["id"], revision=match["revision"])
                choice = self.request("choose", **args)
                self.assertEqual(choice["policy_version"], self.a["version"])
                match = self.request("play", index=choice["choice"], **args)
                self.assertEqual(match["policy_version"], self.a["version"])
        self.assertEqual(match["decisions"][0]["index"], 3)
        self.assertEqual(sum(match["result"]["scores"]), 0)
        self.assertGreater(decide.call_count, len(match["decisions"]))
        self.assertEqual(decide.call_args_list[0].args[0], doudizhu.new_game(9).actor())
        for call in decide.call_args_list:
            view, model = call.args
            self.assertIsInstance(view, View)
            self.assertEqual(model, self.a["model"])

    def test_opening_bots_review_and_lessons(self):
        question = self.request("lessons")["lessons"][0]
        answer = self.request("grade", lesson=question["id"], index=0)
        store.save(self.path, self.b)
        with patch.object(ddz_policy, "choose", wraps=ddz_policy.choose) as decide:
            opening = self.request("start", seat=1)
            decide.assert_called_once_with(doudizhu.new_game(9).actor(), self.b["model"])
        self.assertEqual(opening["view"]["history"][0]["label"], "叫 2 分")
        args = dict(id=opening["id"], revision=opening["revision"])
        analysis = self.request("analyze", **args)
        self.request("play", index=0, **args)
        self.path.write_text("broken")
        with patch.dict(sys.modules, {"evolution.ddz_policy": None}):
            review = self.request("review", id=opening["id"], step=opening["revision"])
            self.assertEqual(self.request("grade", lesson=question["id"], index=0), answer)
        self.assertEqual(review["position"], opening)
        self.assertEqual(review["report"]["choice"], analysis["report"]["choice"])
        self.assertIn("V4.1", review["report"]["note"])
        self.assertEqual(review["analyzed_by"], "ddz-component")

    def test_old_database_missing_publication_fast_and_academy(self):
        del os.environ["PLAYLEMMA_DDZ_CHAMPION"]
        self.restart()
        self.assertNotIn("policy_status", self.catalog())
        old = self.request("start")
        with closing(self.app.connect()) as db, db:
            db.execute("DROP TABLE ddz_policies")
            db.execute("DROP TABLE pp_policies")
            db.execute("INSERT INTO gd_policies VALUES ('gd', 'prior', '{}')")
        os.environ["PLAYLEMMA_DDZ_CHAMPION"] = str(self.path)
        self.restart()
        self.assertEqual(self.catalog()["policy_status"], "baseline")
        missing = self.request("start")
        store.save(self.path, self.a)
        with patch.object(doudizhu, "read_champion", side_effect=AssertionError):
            for match in (old, missing, self.request("start", profile="fast")):
                self.assertNotIn("policy_version", match)
                self.assertNotIn("policy_version", self.request("choose", id=match["id"], revision=0))
            academy = App(["doudizhu"], "academy", self.folder)
            self.assertNotIn("policy_version", academy.catalog()["games"][0])
        with closing(self.app.connect()) as db:
            self.assertEqual(db.execute("SELECT version FROM gd_policies").fetchone()[0], "prior")

    def test_bad_publication_blocks_only_new_standard_tables_and_bad_pin_fails_closed(self):
        store.save(self.path, self.a)
        match = self.request("start")
        valid = json.dumps(self.a)
        for raw in ("{", "[]", valid.replace("{", '{"version":"duplicate",', 1),
                    json.dumps(dict(self.a, rules="GD108-v1")),
                    json.dumps(dict(self.a, version=self.b["version"])),
                    json.dumps(dict(self.a, extra=1)),
                    json.dumps(snapshot(dict(self.a["model"], weights=[99])))):
            with self.subTest(raw=raw):
                self.path.write_text(raw)
                self.assertEqual(self.catalog()["policy_status"], "unavailable")
                with self.assertRaises(Problem) as error:
                    self.request("start")
                self.assertEqual(error.exception.status, 503)
        self.assertEqual(len(self.request("history")["matches"]), 1)
        self.assertNotIn("policy_version", self.request("start", profile="fast"))
        self.assertEqual(self.request("choose", id=match["id"], revision=0)["choice"], 3)
        store.save(self.path, self.b)
        with closing(self.app.connect()) as db, db:
            db.execute("UPDATE ddz_policies SET model=?", (json.dumps(self.b["model"]),))
        for route in ("choose", "play"):
            with self.assertRaises(Problem) as error:
                self.request(route, id=match["id"], revision=0, index=0)
            self.assertEqual(error.exception.status, 503)
        self.assertEqual(self.request("state", id=match["id"]), match)
