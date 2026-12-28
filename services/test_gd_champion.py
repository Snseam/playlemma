"""The standard GD108 table follows promotions only when a new series starts."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from adapters import guandan
from projects.guandan.game import Observation
from .app import App, Problem


def snapshot(model):
    raw = json.dumps(model, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    return dict(rules="GD108-v1", version=hashlib.sha256(raw).hexdigest(), model=model)


class GDChampionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "champion.json"
        self.a = snapshot({"私有参数": "甲", "last": True})
        self.b = snapshot({"私有参数": "乙", "last": False})
        self.policy = ModuleType("evolution.gd_policy")
        self.policy.validate = self.validate
        self.policy.choose = Mock(side_effect=self.choose)
        for p in (patch.dict(sys.modules, {"evolution.gd_policy": self.policy}),
                  patch.dict(os.environ, PLAYLEMMA_GD_CHAMPION=str(self.path)),
                  patch("services.app.secrets.randbits", return_value=3)):
            p.start()
            self.addCleanup(p.stop)
        self.restart()

    @staticmethod
    def validate(model):
        if type(model.get("last")) is not bool:
            raise ValueError("invalid policy")

    def choose(self, obs, model):
        self.assertIsInstance(obs, Observation)
        return len(obs.moves) - 1 if model["last"] else 0

    def restart(self):
        self.app = App(["guandan", "doudizhu"], "full", self.folder)
        self.app.release = {"components": {"guandan": "frozen-component"}}

    def catalog(self):
        return self.app.catalog()["games"][0]

    def publish(self, data):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def request(self, route, **fields):
        result = self.app.request("student", route, dict(game="guandan", **fields))
        self.assertNotIn("私有参数", json.dumps(result, ensure_ascii=False))
        return result

    def play(self, match):
        args = dict(id=match["id"], revision=match["revision"])
        choice = self.request("choose", **args)
        self.assertEqual(choice.get("policy_version"), match.get("policy_version"))
        return self.request("play", **args, index=choice["choice"])

    def test_opening_bots_use_the_pin_and_only_new_standard_tables_read_the_file(self):
        self.publish(self.a)
        with patch.object(guandan, "read_champion", wraps=guandan.read_champion) as read:
            match = self.request("start", seat=1)
            first_move = guandan.actions(guandan.new_game(3))[-1]
            self.assertEqual(match["view"]["history"][0], dict(seat=0, **first_move))
            self.assertIn(self.a["version"][:12], match["view"]["prompt"])
            self.play(match)
            self.request("history")
            self.request("state", id=match["id"])
            self.request("start", profile="fast")
            self.app.request("student", "start", dict(game="doudizhu"))
            academy = App(["guandan"], "academy", self.folder)
            self.assertNotIn("policy_version", academy.catalog()["games"][0])
            read.assert_called_once_with(str(self.path))

    def test_promote_restart_rollback_and_continue(self):
        self.publish(self.a)
        first = self.request("start", policy_version=self.b["version"], model=self.b["model"])
        self.assertEqual(first["policy_version"], self.a["version"])
        self.assertEqual(first["component"], "frozen-component")
        self.publish(self.b)
        self.assertEqual(self.catalog()["policy_version"], self.b["version"])
        self.assertEqual(self.catalog()["component"], "frozen-component")
        second = self.request("start")
        self.assertEqual(second["policy_version"], self.b["version"])
        self.publish(self.a)
        self.restart()
        self.assertEqual(self.request("state", id=first["id"]), first)
        self.assertEqual(self.request("choose", id=second["id"], revision=0)["choice"], 0)
        self.assertEqual(self.request("start")["policy_version"], self.a["version"])
        versions = {r["id"]: r["policy_version"] for r in self.request("history")["matches"]}
        self.assertEqual(versions[second["id"]], self.b["version"])
        self.assertEqual(versions[first["id"]], self.a["version"])
        self.path.write_text("broken")
        self.policy.choose.reset_mock()
        match = first
        for _ in range(100):
            if match["result"]:
                break
            match = self.play(match)
        self.assertTrue(match["can_continue"])
        self.assertEqual(match["decisions"][0]["index"], len(first["actions"]) - 1)
        follow = self.request("start", previous=match["id"])
        self.assertEqual(follow["policy_version"], self.a["version"])
        self.assertEqual(self.request("start", previous=match["id"]), follow)
        calls = self.policy.choose.call_args_list
        self.assertGreater(len(calls), len(match["decisions"]))
        self.assertTrue(all(call.args[1] == self.a["model"] for call in calls))
        del os.environ["PLAYLEMMA_GD_CHAMPION"]
        self.restart()
        self.assertEqual(self.request("choose", id=second["id"], revision=0)["choice"], 0)

    def test_analysis_review_and_lessons_keep_v2(self):
        baseline = self.request("lessons")["lessons"]
        args = dict(lesson=baseline[0]["id"], index=0)
        answer = self.request("grade", **args)
        self.publish(self.a)
        match = self.request("start")
        mid = match["id"]
        expected = guandan.analyze(guandan.new_game(3), "net")
        analysis = self.request("analyze", id=mid, revision=0)
        self.assertEqual(analysis["report"]["choice"], expected["choice"])
        self.assertIn("V2", analysis["report"]["note"])
        self.assertEqual(self.request("grade", **args), answer)
        self.assertEqual(self.request("lessons")["lessons"], baseline)
        self.policy.choose.assert_not_called()
        self.play(match)
        with patch.dict(sys.modules, {"evolution.gd_policy": None}):
            review = self.request("review", id=mid, step=0)
        self.assertEqual(review["position"], match)
        self.assertEqual(review["report"]["choice"], expected["choice"])
        self.assertEqual(review["analyzed_by"], "frozen-component")

    def test_unconfigured_old_database_missing_file_and_other_profiles(self):
        del os.environ["PLAYLEMMA_GD_CHAMPION"]
        with patch.dict(sys.modules, {"evolution.gd_policy": None}):
            self.restart()
            self.assertNotIn("policy_version", self.catalog())
            old = self.request("start")
            self.assertNotIn("policy_version", old)
            with closing(self.app.connect()) as db:
                db.execute("DROP TABLE gd_policies")  # pre-upgrade database
            os.environ["PLAYLEMMA_GD_CHAMPION"] = str(self.path)
            self.restart()
            self.assertEqual(self.catalog()["policy_status"], "baseline")
            self.assertIsNone(self.catalog()["policy_version"])
            missing = self.request("start")
            self.assertNotIn("policy_version", missing)
        self.publish(self.a)
        for row in (old, missing):
            self.assertEqual(self.request("state", id=row["id"]), row)
            self.assertNotIn("policy_version", self.play(row))
        self.assertNotIn("policy_version", self.play(self.request("start", profile="fast")))
        self.assertNotIn("policy_version", self.app.request("student", "start", dict(game="doudizhu")))
        self.policy.choose.assert_not_called()

    def test_bad_publication_blocks_only_new_standard_tables(self):
        self.publish(self.a)
        first = self.request("start")
        valid = json.dumps(self.a)
        for bad in ("{", "[]", valid.replace("{", '{"rules":"bad",', 1),
                    json.dumps(dict(self.a, rules="GD108-v2")),
                    json.dumps(dict(self.a, version=self.b["version"])),
                    json.dumps(dict(self.a, extra=True)),
                    json.dumps(dict(self.a, model=[])),
                    json.dumps(dict(self.a, model={"last": float("nan")})),
                    json.dumps(snapshot({"last": 1}))):
            with self.subTest(bad=bad):
                self.path.write_text(bad)
                self.assertEqual(self.catalog()["policy_status"], "unavailable")
                with self.assertRaises(Problem) as error:
                    self.request("start")
                self.assertEqual(error.exception.status, 503)
        self.assertEqual(len(self.request("history")["matches"]), 1)
        self.assertNotIn("policy_version", self.request("start", profile="fast"))
        self.assertEqual(self.play(first)["policy_version"], self.a["version"])
        self.publish(self.a)
        with patch.dict(sys.modules, {"evolution.gd_policy": None}), self.assertRaises(Problem):
            self.request("start")

    def test_damaged_pin_never_switches_to_current_or_v2(self):
        self.publish(self.a)
        match = self.request("start")
        self.publish(self.b)
        with closing(self.app.connect()) as db, db:
            db.execute("UPDATE gd_policies SET model=?", (json.dumps(self.b["model"]),))
        for route in ("choose", "play"):
            with self.assertRaises(Problem) as error:
                self.request(route, id=match["id"], revision=0, index=0)
            self.assertEqual(error.exception.status, 503)
        self.policy.choose.assert_not_called()
        self.assertEqual(self.request("state", id=match["id"]), match)
