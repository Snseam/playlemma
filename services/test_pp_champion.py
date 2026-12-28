"""A PP45 practice table keeps its public-view player after a league promotion."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from adapters import pp45
from evolution import ddz_policy, gd_policy, policies, pp_publish, publication, store
from pp45.player import View
from .app import App, Problem


class PPChampionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "pp.json"
        # The teaching process must not need access to the league registry.
        with tempfile.TemporaryDirectory() as league:
            home = Path(league)
            self.deep = pp_publish.snapshot(home, "deep")
            version = policies.register(home, dict(policies.BASE, guard=.1))
            self.other = pp_publish.snapshot(home, version)
        for p in (patch.dict(os.environ, PLAYLEMMA_PP_CHAMPION=str(self.path)),
                  patch("services.app.secrets.randbits", return_value=873000001)):
            p.start()
            self.addCleanup(p.stop)
        self.restart()

    def restart(self):
        self.app = App(["pp45"], "full", self.folder)
        self.app.release = dict(components={"pp45": "pp-component"})

    def request(self, route, **fields):
        result = self.app.request("student", route, dict(game="pp45", **fields))
        self.assertNotIn('"model"', json.dumps(result))
        return result

    def test_builtin_and_snapshot_opening_restart_rollback_and_review(self):
        store.save(self.path, self.deep)
        state = pp45.new_game(873000001)
        view = View.from_state(state)
        with patch.object(pp_publish, "choose", wraps=pp_publish.choose) as decide:
            first = self.request("start", seat=1)
            decide.assert_called_once_with(view, self.deep["model"])
        self.assertEqual(first["policy_version"], "deep")
        move = pp45.actions(state)[pp45.choose(state, "standard")]
        self.assertEqual(first["view"]["history"][0], dict(seat=0, **move))
        store.save(self.path, self.other)
        current = self.app.catalog()["games"][0]
        self.assertEqual(current["policy_status"], "champion")
        self.assertEqual(current["policy_version"], self.other["version"])
        match = self.request("start", policy_version="deep", model=self.deep["model"])
        self.assertEqual(match["policy_version"], self.other["version"])
        self.assertIn(self.other["version"][:12], match["view"]["prompt"])
        store.save(self.path, self.deep)
        self.restart()
        self.assertEqual(self.request("start")["policy_version"], "deep")
        self.assertEqual(self.request("state", id=first["id"]), first)
        versions = {r["id"]: r["policy_version"] for r in self.request("history")["matches"]}
        self.assertEqual(versions[match["id"]], self.other["version"])
        self.assertEqual(versions[first["id"]], "deep")

        self.path.write_text("broken")
        args = dict(id=match["id"], revision=match["revision"])
        with patch.object(pp_publish, "choose", wraps=pp_publish.choose) as decide:
            choice = self.request("choose", **args)
            decide.assert_called_once_with(view, self.other["model"])
            self.assertEqual(choice["policy_version"], self.other["version"])
            played = self.request("play", **args, index=choice["choice"])
            self.assertGreater(decide.call_count, 1)
            for call in decide.call_args_list:
                self.assertIsInstance(call.args[0], View)
                self.assertEqual(call.args[1], self.other["model"])
        self.assertEqual(played["policy_version"], self.other["version"])
        with patch.dict(sys.modules, {"evolution.pp_publish": None}):
            review = self.request("review", id=match["id"], step=match["revision"], objective="win")
        self.assertEqual(review["position"], match)
        self.assertEqual(review["analyzed_by"], "pp-component")
        expected = pp45.analyze(state, "win", include=choice["choice"])
        self.assertEqual(review["report"]["actions"], expected["actions"])
        self.assertEqual(review["report"]["choice"], expected["choice"])
        self.assertIn("V12", review["report"]["note"])
        del os.environ["PLAYLEMMA_PP_CHAMPION"]
        self.restart()
        self.assertEqual(self.app.catalog()["games"][0]["policy_status"], "baseline")
        self.assertEqual(self.request("choose", id=first["id"], revision=first["revision"])["policy_version"],
                         "deep")

    def test_without_snapshot_other_profiles_and_lessons_never_depend_on_a_publication(self):
        with patch.dict(sys.modules, {"evolution.pp_publish": None}):
            self.assertEqual(self.app.catalog()["games"][0]["policy_status"], "baseline")
            old = self.request("start")
            self.assertNotIn("policy_version", old)
        lesson = self.request("lessons")["lessons"][0]
        args = dict(lesson=lesson["id"], index=0, objective="net")
        grade = self.request("grade", **args)
        store.save(self.path, self.other)
        with patch.object(pp45, "read_champion", side_effect=AssertionError):
            for profile in ("fast", "win", "net", "balanced"):
                self.assertNotIn("policy_version", self.request("start", profile=profile))
            self.assertNotIn("policy_version", self.request("choose", id=old["id"], revision=0))
            self.assertEqual(self.request("grade", **args), grade)
            academy = App(["pp45"], "academy", self.folder)
            self.assertNotIn("policy_version", academy.catalog()["games"][0])

    def test_invalid_publication_and_damaged_pin_are_isolated(self):
        store.save(self.path, self.other)
        match = self.request("start")
        valid = json.dumps(self.deep)
        for raw in ("{", valid.replace("{", '{"rules":"other",', 1),
                    json.dumps(dict(self.deep, rules="GD108-v1")),
                    json.dumps(dict(self.deep, model=self.other["model"])),
                    json.dumps(dict(self.other, version="0" * 64))):
            with self.subTest(raw=raw):
                self.path.write_text(raw)
                self.assertEqual(self.app.catalog()["games"][0]["policy_status"], "unavailable")
                with self.assertRaises(Problem) as error:
                    self.request("start")
                self.assertEqual(error.exception.status, 503)
        self.assertEqual(len(self.request("history")["matches"]), 1)
        self.assertNotIn("policy_version", self.request("start", profile="fast"))
        store.save(self.path, self.deep)
        with closing(self.app.connect()) as db, db:
            db.execute("UPDATE pp_policies SET model=?", (json.dumps(self.deep["model"]),))
        for route in ("choose", "play"):
            with self.assertRaises(Problem) as error:
                self.request(route, id=match["id"], revision=0, index=0)
            self.assertEqual(error.exception.status, 503)
        self.assertEqual(self.request("state", id=match["id"]), match)

    def test_three_publications_share_a_database_without_crossing_games(self):
        publication.publish(self.path, self.deep)
        versions = {"pp45": "deep"}
        paths = {}
        for game, key, model in (("doudizhu", "DDZ", ddz_policy.baseline()),
                                 ("guandan", "GD", gd_policy.baseline())):
            path = self.folder / f"{game}.json"
            paths[f"PLAYLEMMA_{key}_CHAMPION"] = str(path)
            versions[game] = store.digest(model)
            publication.publish(path, dict(rules=model["rules"], version=versions[game], model=model))
        with patch.dict(os.environ, paths):
            app = App(list(versions), "engine", self.folder)
        for game, version in versions.items():
            match = app.request("student", "start", dict(game=game))
            self.assertEqual(match["policy_version"], version)
            rows = app.request("student", "history", dict(game=game))["matches"]
            self.assertEqual([row["policy_version"] for row in rows], [version])
        self.path.write_text("broken")
        statuses = {g["id"]: g["policy_status"] for g in app.catalog()["games"]}
        self.assertEqual(statuses, dict(pp45="unavailable", doudizhu="champion", guandan="champion"))
