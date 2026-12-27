"""Exercise the local manager without controlling a real deployment."""
from http.client import HTTPConnection
import json
import subprocess
import threading
import unittest
from unittest.mock import patch

from .server import GAMES, ROOT, arguments, manager


class ManagerTests(unittest.TestCase):
    def test_command_arguments(self):
        data = dict(cmd="up", games=list(GAMES), backend="local", mode="full", port=8765, offline=True)
        self.assertEqual(arguments(data), [
            str(ROOT / "playlemma"), "up", *GAMES, "--mode", "full", "--backend", "local",
            "--port", "8765", "--offline", "--json"])
        self.assertEqual(arguments(dict(cmd="rollback", games=["guandan"]))[1:],
                         ["rollback", "guandan", "--json"])
        kit = arguments(dict(data, offline=False, bundle="/tmp/ignored"), "a" * 64)
        self.assertEqual(kit[-6:], ["--bundle", str(ROOT / "playlemma.tar.gz"),
                                    "--sha256", "a" * 64, "--offline", "--json"])
        self.assertEqual(arguments(dict(cmd="status"), "a" * 64)[1:], ["status", "--json"])
        for change in (dict(cmd="pack"), dict(games=[]), dict(games=["--home"]),
                       dict(games=["pp45", "pp45"]), dict(mode="other"), dict(backend="shell"),
                       dict(port=True), dict(port="1234"), dict(port=1023), dict(port=65536)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                arguments({**data, **change})

    @patch("manager.server.subprocess.run")
    def test_credential_origin_lock_and_command_boundary(self, run):
        server = manager()
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)

        def request(path="/manage", body='{"cmd":"status"}', **overrides):
            headers = {"Host": server.host, "Origin": "http://" + server.host,
                       "X-Manager": server.secret, "Content-Type": "application/json"}
            conn = HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request("POST" if body is not None else "GET", path, body, headers | overrides)
                response = conn.getresponse()
                return response.status, response.read()
            finally:
                conn.close()

        code, html = request("/", None)
        self.assertEqual(code, 200)
        self.assertNotIn(server.secret.encode(), html)
        self.assertEqual(request("/server.py", None)[0], 404)
        for headers in ({"Host": "example.org"}, {"Origin": "https://example.org"},
                        {"X-Manager": ""}, {"X-Manager": "invalid"}):
            self.assertEqual(request(**headers)[0], 403)
        self.assertEqual(request(body='{"cmd":"unknown"}')[0], 400)
        self.assertEqual(request(body=" " * 2049)[0], 400)
        with server.lock:
            self.assertEqual(request()[0], 409)
        run.assert_not_called()
        run.return_value = subprocess.CompletedProcess([], 0, '{"ok":true,"status":"empty"}')
        code, data = request()
        self.assertEqual((code, json.loads(data)["status"]), (200, "empty"))
        self.assertEqual(run.call_args.args[0], [str(ROOT / "playlemma"), "status", "--json"])
        self.assertNotIn("shell", run.call_args.kwargs)
