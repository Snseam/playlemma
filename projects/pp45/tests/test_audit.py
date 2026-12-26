"""Build duplicate-deal logs through the real arena with local fake replies."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from pp45 import arena
from pp45.audit import audit


def _reply(model, effort, prompt, sizes):
    choices = [n - 1 for n in sizes]
    return dict(actions=choices, raw=json.dumps(dict(actions=choices)), thread=str(uuid4()),
                seconds=0.0, usage={})


class AuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        players = [arena.Player.parse(p) for p in ("luna/v0", "sol/v0")]
        config = dict(players=list(map(str, players)), seed=73, deals=2, batch=3,
                      models={p.name: p.model for p in players}, cli="simulation")
        arena.save(self.root / "config.json", config)
        with patch.object(arena, "invoke", side_effect=_reply), redirect_stdout(io.StringIO()):
            arena.play(arena.schedule(players, 73, 2), self.root, max_batch=3, workers=1)
        self.path = self.root / "games.json"
        self.games = json.loads(self.path.read_text())
        self.call = next((self.root / "calls").glob("*.json"))
        self.event = json.loads(self.call.read_text())

    def test_valid_replay_and_counts(self):
        self.event["errors"] = ["transient"]
        arena.save(self.call, self.event)
        with patch.object(arena, "invoke", side_effect=AssertionError("network call")):
            counts = audit(self.root)
            self.assertEqual(audit(self.root, fast=True), counts)
        self.assertEqual(counts["games"], 4)
        self.assertEqual(counts["retries"], 1)
        self.assertGreater(counts["forced"], 0)
        self.assertGreater(counts["decisions"], counts["calls"])
        self.assertEqual(counts["forced"] + counts["decisions"],
                         sum(len(g["moves"]) for g in self.games))

    def test_reject_altered_log(self):
        record = self.games[0]
        for field, bad in (("first", 1-record["first"]), ("hands", ["", ""]),
                           ("scores", [0, 0]), ("winner", True), ("left", ["", ""]),
                           ("bombs", [99, 99]), ("players", record["players"][::-1])):
            with self.subTest(field=field), patch.dict(record, {field: bad}):
                arena.save(self.path, self.games)
                with self.assertRaises(ValueError):
                    audit(self.root)
        for field, bad in (("row", 73), ("source", "forced"), ("choice", -1),
                           ("legal", 1), ("seat", -1), ("move", "bad")):
            with self.subTest(field=field), patch.dict(record["moves"][0], {field: bad}):
                arena.save(self.path, self.games)
                with self.assertRaises(ValueError):
                    audit(self.root)
        arena.save(self.path, self.games[:-1])
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_reject_altered_call_even_in_fast_mode(self):
        for field, bad in (("prompt", self.event["prompt"] + "hidden hand"),
                           ("raw", '{"actions":[-1]}'), ("actions", []), ("model", "other")):
            with self.subTest(field=field), patch.dict(self.event, {field: bad}):
                arena.save(self.call, self.event)
                with self.assertRaises(ValueError):
                    audit(self.root, fast=True)

    def test_reject_rehashed_hidden_text(self):
        from hashlib import sha256
        self.event["prompt"] += " concealed state"
        new_key = sha256((self.event["model"] + " low\n" + self.event["prompt"]).encode()).hexdigest()
        for game in self.games:
            for step in game["moves"]:
                if step["source"] == self.call.stem:
                    step["source"] = new_key
        arena.save(self.path, self.games)
        arena.save(self.call.with_name(new_key + ".json"), self.event)
        self.call.unlink()
        with self.assertRaisesRegex(ValueError, "prompt/view"):
            audit(self.root)
