from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase

from pp45.engine import deal
from pp45.player import View
from . import arena, peer, runtime
from .bot import Client


class PeerTests(TestCase):
    def test_projection_across_full_games(self):
        for seed in range(12):
            s = deal(seed)
            while s.winner is None:
                turn = arena.frame(s,s.turn)
                self.assertEqual(peer.public_view(turn),View.from_state(s))
                forged = deepcopy(turn)
                forged["actions"][0]["rank"] = -1
                with self.assertRaises(ValueError):
                    peer.public_view(forged)
                s = s.play(s.actions()[0])

    def test_remote_scores_isolated(self):
        with TemporaryDirectory() as td:
            home = Path(td)
            with arena.Server(home/"remote") as server:
                thread = Thread(target=server.serve_forever,daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}"
                    rows = peer.play(home/"local", url, 2)
                    self.assertEqual(len(rows),2)
                    self.assertFalse(any(r["verified"] for r in rows))
                    self.assertEqual(runtime.status(home/"local")["events"],0)
                    self.assertEqual(runtime.status(home/"remote")["eligible"],0)
                    self.assertEqual(Client(url).call("board")["reports"],[])
                finally:
                    server.shutdown()
                    thread.join()
        for invalid in ("http://example.org", "https://name@host/path", "https://host/?token=foo"):
            with self.assertRaises(ValueError):
                Client(invalid)
