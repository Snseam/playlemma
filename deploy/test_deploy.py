"""Exercise the installed CLI against disposable profiles and the real HTTP application."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifacts
import runtime


def post(port, route, cookie="", **payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/api/" + route, json.dumps(payload),
                     {"Cookie": cookie, "Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise AssertionError((response.status, data))
        return data, response.getheader("Set-Cookie", cookie).split(";")[0]
    finally:
        conn.close()


class Deployment(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="PlayLemma test ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.home = self.root / "home"
        self.profile = self.home / "profiles/default"
        self.cli = artifacts.ROOT / "playlemma"
        self.port = runtime.free_port()
        self.addCleanup(self.shutdown)

    def shutdown(self):
        subprocess.run([self.cli, "down", "--home", self.home], capture_output=True, timeout=30)

    def call(self, *args, code=0):
        proc = subprocess.run([self.cli, *args, "--home", self.home, "--json"], text=True,
                              capture_output=True, timeout=180)
        self.assertEqual(proc.returncode, code, f"{args}\n{proc.stdout}\n{proc.stderr}")
        return json.loads(proc.stdout)

    def fixture(self, *games):
        """Edit deployable copies only. Never mutate another team's source or archive."""
        self.source = self.root / "source"
        parts = {k: artifacts.from_tree(k) for k in ("common", *games)}
        artifacts.assemble(parts, self.source)
        if "pp45" in games:
            name = "projects/pp45/SHA256SUMS.json"
            shutil.copyfile(artifacts.ROOT / name, self.source / name)
        shutil.copytree(artifacts.DEPLOY, self.source / "deploy")
        self.cli = Path(shutil.copy(artifacts.ROOT / "playlemma", self.source))

    def test_three_games_academy_concurrent_and_stopped(self):
        config = self.root / "local.json"
        artifacts.write(config, dict(mode="academy", games=list(artifacts.GAMES),
                                     offline=True, port=self.port))
        with ThreadPoolExecutor(max_workers=2) as pool:
            both = list(pool.map(lambda _: self.call("up", "--config", config), range(2)))
        self.assertEqual({s["pid"] for s in both}, {both[0]["pid"]})
        self.assertEqual(sum(s.get("reused", False) for s in both), 1)
        self.assertFalse((self.profile / "venvs").exists())
        self.assertFalse(list(self.profile.rglob("*.so")))
        self.assertEqual(self.call("status")["status"], "running")
        result = self.call("smoke")
        for key, rules in runtime.RULES.items():
            self.assertEqual(result["smoke"]["games"][key]["rules"], rules)
            self.assertGreater(result["smoke"]["games"][key]["lessons"], 0)
        self.assertGreater(len(self.call("logs", "--tail", "2")["logs"]), 0)
        self.assertEqual(self.call("down")["status"], "stopped")
        self.assertEqual(self.call("down")["status"], "stopped")
        again = self.call("up", "--offline")
        self.assertEqual(again["release"], result["release"])
        self.assertNotEqual(again["pid"], result["pid"])

    def test_port_and_unowned_pid(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", self.port))
            sock.listen()
            conflict = self.call("up", "guandan", "--port", str(self.port), code=1)
            self.assertIn("端口", conflict["error"])
            self.assertEqual(self.call("status")["status"], "empty")
        link = self.profile / "instances/test"
        link.parent.mkdir()
        link.symlink_to(self.root)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                                 start_new_session=True)
        try:
            artifacts.write(self.profile / "running.json",
                            dict(spec=dict(backend="local"), pid=child.pid, token="test", alias=str(link)))
            self.call("down")
            self.assertIsNone(child.poll())
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_rebind_wait_only_for_same_verified_port(self):
        with socket.socket() as occupied:
            occupied.bind((runtime.HOST, self.port))
            occupied.listen(1)
            with patch.object(runtime.time, "sleep", side_effect=AssertionError("unexpected wait")):
                with self.assertRaises(ValueError):
                    runtime.free_port(self.port)
                with self.assertRaises(ValueError):
                    runtime.free_port(self.port, released_port=self.port + 1)
            with patch.object(runtime.time, "monotonic", side_effect=[10, 19]):
                with self.assertRaises(ValueError):
                    runtime.free_port(self.port, released_port=self.port)
            timer = threading.Timer(0.25, occupied.close)
            timer.start()
            try:
                self.assertEqual(runtime.free_port(self.port, released_port=self.port), self.port)
            finally:
                timer.join()

    def test_upgrade_running_record_requires_verified_components(self):
        original = self.call("up", "guandan", "--port", str(self.port), "--offline")
        record = self.profile / "running.json"
        old = artifacts.read(record)
        old.pop("components")
        for cmd in ("smoke", "up"):
            artifacts.write(record, old)
            result = self.call(cmd)
            self.assertEqual(result["pid"], original["pid"])
            self.assertEqual(artifacts.read(record)["components"], original["components"])
            self.assertEqual(result["smoke"]["games"]["guandan"]["rules"], "GD108-v1")
            if cmd == "up":
                self.assertTrue(result["reused"])
        artifacts.write(record, old)
        metadata = self.profile / "releases" / original["release"] / "app/release.json"
        content = artifacts.read(metadata)
        content["components"]["guandan"] = "0" * 64
        artifacts.write(metadata, content)
        for cmd in ("smoke", "up"):
            self.assertIn("摘要", self.call(cmd, code=1)["error"])
            self.assertNotIn("components", artifacts.read(record))

    def test_update_and_rollback_preserve_records_and_other_games(self):
        self.fixture("pp45", "guandan")
        original = self.call("up", "pp45", "guandan", "--mode", "academy",
                             "--port", str(self.port), "--offline")
        bank, cookie = post(self.port, "lessons", game="pp45")
        lesson = bank["lessons"][0]["id"]
        post(self.port, "grade", cookie, game="pp45", lesson=lesson, index=0, reason="before")
        with (self.source / "adapters/pp45.py").open("a") as f:
            print("\n# test candidate", file=f)
        with (self.source / "adapters/guandan.py").open("a") as f:
            print("\n# independent candidate", file=f)
        self.assertTrue(self.call("up")["reused"])
        changed = self.call("update", "pp45", "--offline")
        self.assertTrue(Path(changed["backup"]).is_file())
        self.assertNotEqual(original["components"]["pp45"], changed["components"]["pp45"])
        self.assertEqual(original["components"]["guandan"], changed["components"]["guandan"])
        post(self.port, "grade", cookie, game="pp45", lesson=lesson, index=1, reason="after")
        other = self.call("update", "guandan")
        restored = self.call("rollback", "pp45", "--offline")
        self.assertEqual(restored["components"]["guandan"], other["components"]["guandan"])
        self.assertEqual(restored["components"]["pp45"], original["components"]["pp45"])
        progress = post(self.port, "lessons", cookie, game="pp45")[0]["progress"][lesson]
        self.assertEqual((progress["attempts"], progress["reason"]), (2, "after"))
        with closing(sqlite3.connect(Path(restored["data_dir"]) / "playlemma.db")) as db:
            versions = db.execute("SELECT component FROM attempts ORDER BY updated").fetchall()
            self.assertEqual(versions, [(s["components"]["pp45"],) for s in (original, changed)])

    def test_bad_update_keeps_pid_and_validates_database_copy(self):
        self.fixture("guandan")
        original = self.call("up", "guandan", "--port", str(self.port), "--offline")
        self.assertFalse((self.profile / "venvs").exists())
        server = self.source / "services/app.py"
        pristine = server.read_text()
        server.write_text(pristine.replace("return dict(ok=True, games=checks)",
                                           "return dict(ok=True, games={})"))
        self.assertIn("冒烟", self.call("update", code=1)["error"])
        self.assertEqual(self.call("status")["pid"], original["pid"])
        server.write_text(pristine.replace("db.executescript(SCHEMA)",
                                           'db.executescript(SCHEMA + "DROP TABLE attempts;")'))
        self.assertIn("attempts", self.call("update", code=1)["error"])
        self.assertEqual(self.call("status")["pid"], original["pid"])
        self.assertEqual(self.call("smoke")["release"], original["release"])
        self.call("rollback", code=1)

    def test_status_retains_failed_smoke_until_recovery(self):
        self.fixture("guandan")
        self.call("up", "guandan", "--port", str(self.port))
        record = self.profile / "running.json"
        original = artifacts.read(record)
        artifacts.write(record, dict(original, components={"guandan": "0" * 64}))
        self.assertIn("摘要", self.call("smoke", code=1)["error"])
        self.assertEqual(self.call("status", code=1)["status"], "unhealthy")
        artifacts.write(record, original)
        self.assertTrue(self.call("smoke")["ok"])
        self.assertEqual(self.call("status")["status"], "running")

    def test_failure_isolation_for_missing_file_and_runtime_import(self):
        self.fixture(*artifacts.GAMES)
        (self.source / "projects/pp45/compact_data/v8-6.bin").write_bytes(b"damaged")
        (self.source / "adapters/guandan.py").write_text('raise RuntimeError("bad import")\n')
        partial = self.call("up", *artifacts.GAMES, "--mode", "full", "--port", str(self.port),
                            "--offline", "--timeout", "15", code=2)
        self.assertEqual(set(partial["failed"]), {"guandan", "pp45"})
        self.assertIn("v8-6.bin", partial["failed"]["pp45"])
        self.assertEqual(partial["games"], ["doudizhu"])
        self.assertEqual(self.call("status")["status"], "running")
        self.assertIn("doudizhu", self.call("smoke")["smoke"]["games"])

    def test_cutover_failure_restarts_prior_release(self):
        self.fixture("doudizhu")
        first = self.call("up", "doudizhu", "--port", str(self.port), "--offline")
        server = self.source / "services/server.py"
        code = server.read_text().replace("args = parser.parse_args()",
            f"args = parser.parse_args()\n    if args.port == {self.port}: raise SystemExit(1)")
        server.write_text(code)
        self.assertIn("原服务已恢复", self.call("update", "--timeout", "15", code=1)["error"])
        recovered = self.call("smoke")
        self.assertNotEqual(recovered["pid"], first["pid"])
        self.assertEqual(recovered["release"], first["release"])
        self.assertEqual(recovered["status"], "running")

    @unittest.skipUnless(shutil.which("openssl"), "OpenSSL CLI unavailable")
    def test_https_signature_and_offline_gate(self):
        key, pub, cert, cfg = (self.root / n for n in ("key.pem", "pub.pem", "cert.pem", "tls.conf"))
        cfg.write_text("[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n"
                       "[dn]\nCN=127.0.0.1\n[ext]\nsubjectAltName=IP:127.0.0.1\n")
        subprocess.run(["openssl", "req", "-x509", "-nodes", "-newkey", "rsa:2048", "-days", "1",
                        "-config", cfg, "-keyout", key, "-out", cert], capture_output=True, check=True)
        subprocess.run(["openssl", "pkey", "-in", key, "-pubout", "-out", pub], check=True)
        bundle = self.root / "signed.tar.gz"
        signed = self.call("pack", "doudizhu", "-o", bundle, "--sign-key", key)
        signature = Path(signed["signature"])
        trust = ["--public-key", pub, "--signature", signature]
        downloads = []

        class Server(BaseHTTPRequestHandler):
            def do_GET(self):
                downloads.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(bundle.read_bytes())

            def log_message(self, *args):
                pass

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        with HTTPServer(("127.0.0.1", 0), Server) as server, patch.dict(os.environ, {
                "SSL_CERT_FILE": str(cert), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
            server.socket = context.wrap_socket(server.socket, server_side=True)
            url = f"https://127.0.0.1:{server.server_port}/signed.tar.gz"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.call("install", "--offline", "--bundle", url, *trust, code=1)
                self.assertEqual(downloads, [])
                installed = self.call("install", "--bundle", url, *trust)
                self.assertEqual(installed["release"], signed["release"])
                self.assertEqual(downloads, ["/signed.tar.gz"])
            finally:
                server.shutdown()
                thread.join(timeout=2)
        signature.write_bytes(b"invalid")
        self.call("verify", "--bundle", bundle, *trust, code=1)

    def test_install_offline_corruption_and_whitelist(self):
        bundle = self.root / "portable.tar.gz"
        published = self.call("pack", *artifacts.GAMES, "-o", bundle)
        duplicate = self.call("pack", *artifacts.GAMES, "-o", self.root / "b.tar.gz")
        self.assertEqual(published["sha256"], duplicate["sha256"])
        with tarfile.open(bundle) as archive:
            names = set(archive.getnames())
            self.assertTrue({"services/static/style.css", "services/static/app.js",
                             "services/static/index.html", "services/static/prof.svg"} <= names)
            self.assertFalse(any("v14" in n or "cache/" in n or "benchmarks/" in n for n in names))
            inputs = [n for n in names if n.startswith(artifacts.PP45) and not n.endswith(artifacts.NATIVE)]
            self.assertEqual(sorted(inputs), sorted(artifacts.PP45 + n for n in artifacts.PP45_DATA))
            self.assertEqual(sum(archive.getmember(n).size for n in inputs), 749032)
        self.call("install", "--bundle", bundle, "--sha256", "1" * 64, code=1)
        self.call("verify", "--bundle", bundle, code=1)
        self.call("install", "--offline", "--bundle", "https://invalid.example/test.tar.gz",
                  "--sha256", published["sha256"], code=1)
        first = self.call("install", "--offline", "--bundle", bundle, "--sha256", published["sha256"],
                          "--mode", "academy", "--port", str(self.port))
        self.assertEqual(first["status"], "installed")
        self.assertEqual(self.call("up", "--offline")["release"], published["release"])
        self.call("down")
        app = self.profile / "releases" / published["release"] / "app"
        (app / "projects/pp45/compact_data/small-5.bin").write_bytes(b"tampered")
        self.assertIn("small-5.bin", self.call("verify", code=1)["error"])
        self.call("up", "--offline", code=1)

    @unittest.skipUnless(all((artifacts.ROOT / (artifacts.PP45 + n)).is_file() for n in artifacts.PP_EXTRA),
                         "optional pp45-models assets not hydrated")
    def test_pp_inference_bundle_is_complete_and_opt_in(self):
        bundle = self.root / "pp.tar.gz"
        self.call("pack", "doudizhu", "--with-pp-inference", "-o", bundle, code=1)
        published = self.call("pack", "pp45", "--with-pp-inference", "-o", bundle)
        with tarfile.open(bundle) as archive:
            names = set(archive.getnames())
            self.assertEqual({n for n in names if n.startswith("evolution/")}, set(artifacts.PP_INFERENCE))
            self.assertTrue({artifacts.PP45 + n for n in artifacts.PP_EXTRA} <= names)
            self.assertFalse(any("v14" in n or "/cache/" in n for n in names))
        self.call("verify", "--offline", "--bundle", bundle, "--sha256", published["sha256"])
        _, files = artifacts.from_tree("pp45")
        files[artifacts.PP_INFERENCE[0]] = "a" * 64
        with self.assertRaisesRegex(ValueError, "缺少"):
            artifacts.validate(self.root, "pp45", files)

    @unittest.skipUnless(all((artifacts.ROOT / n).is_file() for n in artifacts.GD_INPUTS),
                         "optional guandan-benchmarks / V10-V11 assets not hydrated")
    def test_guandan_inference_bundle_is_exact_and_opt_in(self):
        bundle = self.root / "gd.tar.gz"
        self.call("pack", "doudizhu", "--with-gd-inference", "-o", bundle, code=1)
        published = self.call("pack", "guandan", "--with-gd-inference", "-o", bundle)
        with tarfile.open(bundle) as archive:
            names = set(archive.getnames())
            self.assertEqual({n for n in names if n.startswith(("research/", "benchmarks/"))},
                             set(artifacts.GD_INPUTS))
            self.assertTrue({"evolution/gd_policy.py", "evolution/gd_native.py",
                             "engines/guandan/stage.py", artifacts.GD_LOCK} <= names)
            self.assertFalse(any("/cache/" in n or n.endswith(".so") for n in names))
        self.call("verify", "--offline", "--bundle", bundle, "--sha256", published["sha256"])
        _, files = artifacts.from_tree("guandan")
        files[artifacts.GD_LOCK] = artifacts.sha(artifacts.ROOT / artifacts.GD_LOCK)
        with self.assertRaisesRegex(ValueError, "掼蛋推理清单"):
            artifacts.validate(self.root, "guandan", files)

    def test_tar_path_and_link_rejection(self):
        for i, path in enumerate(["../outside", "/absolute", "services/evil.py"]):
            file = self.root / f"malicious{i}.tgz"
            with tarfile.open(file, "w:gz") as tar:
                info = tarfile.TarInfo(path)
                if i == 2:
                    info.type = tarfile.SYMTYPE
                    info.linkname = "../outside"
                tar.addfile(info, io.BytesIO())
            failure = self.call("verify", "--bundle", file, "--sha256", artifacts.sha(file), code=1)
            self.assertIn("归档", failure["error"])
        self.assertFalse((self.root / "outside").exists())

    def test_config_rejects_invalid_inputs(self):
        for config in [dict(games=["unknown"]), dict(games=["pp45", "pp45"]),
                       dict(backend="remote"), dict(port=True), dict(profile="../x"), dict(host="0.0.0.0")]:
            path = self.root / "bad.json"
            artifacts.write(path, config)
            self.assertFalse(self.call("doctor", "--config", path, code=1)["ok"])

    @unittest.skipUnless(shutil.which("docker"), "Compose CLI unavailable")
    def test_compose_config_without_daemon(self):
        instance = dict(spec=dict(games=list(artifacts.GAMES), mode="full", port=self.port),
                        token="test", data=str(self.root), image="sha256:" + "1" * 64)
        conf = json.loads(runtime.compose(instance, "config", "--format", "json"))
        service = conf["services"]["playlemma"]
        self.assertEqual(service["ports"][0]["host_ip"], "127.0.0.1")
        self.assertEqual(service["pull_policy"], "never")
        self.assertEqual(service["command"][5:8], list(artifacts.GAMES))
        self.assertEqual(service["volumes"][0]["target"], "/data")

    def test_gpu_inventory_does_not_select_gpu(self):
        def response(cmd):
            return "NVIDIA GeForce RTX 3090, 000.01, 24576, 21000" if "nvidia" in cmd[0] else ""
        with patch.object(runtime, "optional", response), patch("shutil.which", side_effect=lambda name: name):
            info = runtime.machine(self.root)
        self.assertEqual(info["nvidia"][0]["free_mib"], "21000")
        self.assertEqual(info["device"], "cpu")

    @unittest.skipUnless(os.environ.get("PLAYLEMMA_WHEEL_DIR"), "provide a local CPython 3.12 wheel")
    def test_full_native_offline(self):
        tar = self.root / "offline.tgz"
        self.call("pack", "-o", tar, "--offline", "--wheel-dir", os.environ["PLAYLEMMA_WHEEL_DIR"])
        result = self.call("up", "--bundle", tar, "--sha256", artifacts.sha(tar),
                           "--offline", "--port", str(self.port))
        self.assertEqual(set(result["smoke"]["games"]), set(artifacts.GAMES))
        self.assertEqual(result["smoke"]["games"]["pp45"]["method"], "v12-common-world-rollout")
        self.call("down")
        engine = self.call("up", "--mode", "engine", "--offline")
        self.assertNotIn("lessons", engine["smoke"]["games"]["pp45"])
        self.assertEqual((self.profile / "service.log").read_text().count("make -j1 build"), 1)
        self.call("down")
        library = next((self.profile / "releases").rglob("*.so"))
        library.write_bytes(b"corrupt")
        self.assertIn("原生库", self.call("verify", code=1)["error"])


if __name__ == "__main__":
    unittest.main()
