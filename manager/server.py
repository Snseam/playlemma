"""Owner-only loopback UI. No deployment operations in the game server."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import subprocess
import threading
import webbrowser


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GAMES = ("pp45", "guandan", "doudizhu")
ASSETS = {"/": ("index.html", "text/html"), "/manager.js": ("manager.js", "text/javascript"),
          "/manager.css": ("manager.css", "text/css")}
COMMANDS = ("doctor", "up", "down", "update", "rollback", "status", "logs", "smoke", "verify")


def arguments(data, bundle_digest=None):
    if not isinstance(data, dict) or data.get("cmd") not in COMMANDS:
        raise ValueError("不支持此操作")
    cmd = data["cmd"]
    args = [str(ROOT / "playlemma"), cmd]
    if cmd in ("doctor", "up", "update", "rollback"):
        games = data.get("games")
        if not (isinstance(games, list) and 1 <= len(games) <= len(GAMES)
                and all(g in GAMES for g in games) and len(set(games)) == len(games)):
            raise ValueError("请选择游戏")
        args.extend(games)
    if cmd in ("doctor", "up"):
        mode, backend, port = data.get("mode"), data.get("backend"), data.get("port")
        if mode not in ("engine", "academy", "full") or backend not in ("local", "compose"):
            raise ValueError("无效的服务类型或运行环境")
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("请使用 1024 到 65535 之间的端口")
        args.extend(["--mode", mode, "--backend", backend, "--port", str(port)])
    if cmd == "logs":
        args.extend(["--tail", "60"])
    if cmd in ("doctor", "up", "update", "rollback"):
        if bundle_digest and cmd != "rollback":
            args.extend(["--bundle", str(ROOT / "playlemma.tar.gz"), "--sha256", bundle_digest])
        if bundle_digest or data.get("offline") is True:
            args.append("--offline")
    return args + ["--json"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, content, mime="application/json"):
        body = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "form-action 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in ASSETS or self.headers.get("Host") != self.server.host:
            return self.reply(404, {})
        path, mime = ASSETS[self.path]
        self.reply(200, (HERE / path).read_bytes(), mime)

    def do_POST(self):
        if (self.path != "/manage" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or not secrets.compare_digest(self.headers.get("X-Manager", "").encode(),
                                              self.server.secret.encode())):
            return self.reply(403, {"error": "请从本机管理入口重新打开"})
        size = self.headers.get("Content-Length", "")
        if not size.isascii() or not size.isdigit() or len(size) > 4 or int(size) > 2048:
            return self.reply(400, {"error": "请求长度无效"})
        if not self.server.lock.acquire(blocking=False):
            return self.reply(409, {"error": "已有部署任务正在执行"})
        try:
            self.connection.settimeout(10)
            args = arguments(json.loads(self.rfile.read(int(size))), self.server.bundle_digest)
            result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=2400)
            try:
                data = json.loads(result.stdout)
            except ValueError:
                data = {"ok": False, "error": result.stderr.strip()[-800:] or "命令未返回结果"}
            if self.server.bundle_digest:
                data["offline_kit"] = True
            self.reply(200, data)
        except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
            self.reply(400, {"error": str(exc)})
        finally:
            self.server.lock.release()


class LocalHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        # Skip socket.getfqdn() to avoid multi-second reverse-DNS stalls on macOS/offline hosts.
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def manager():
    manifest = HERE / "bundle.sha256"
    digest = None
    if manifest.exists():
        digest = manifest.read_text().strip()
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("离线包摘要无效")
    server = LocalHTTPServer(("127.0.0.1", 0), Handler)
    server.bundle_digest = digest
    server.host = f"127.0.0.1:{server.server_port}"
    server.secret = secrets.token_urlsafe(32)
    server.lock = threading.Lock()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    with manager() as httpd:
        url = f"http://{httpd.host}/#{httpd.secret}"
        print("仅供本机使用。关闭此窗口或按 Ctrl+C 退出管理，已部署的服务继续运行。", flush=True)
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
