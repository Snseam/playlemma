"""PlayLemma HTTP server for a private local deployment."""
import argparse
import hashlib
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import traceback
from urllib.parse import urlsplit

from .app import App, GAMES, MODES, Problem, encode


STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/prof.svg": ("prof.svg", "image/svg+xml")}
ROUTES = {"start", "state", "play", "choose", "analyze", "review", "history", "lessons", "grade"}


class Handler(BaseHTTPRequestHandler):
    server_version = "PlayLemma/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, result, kind="application/json"):
        body = result if isinstance(result, bytes) else encode(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if getattr(self, "new_token", None):
            self.send_header("Set-Cookie", f"playlemma={self.new_token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000")
        self.end_headers()
        self.wfile.write(body)

    def player(self):
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except CookieError:
            pass
        token = jar["playlemma"].value if "playlemma" in jar else ""
        if not re.fullmatch("[a-f0-9]{64}", token):
            token = self.new_token = secrets.token_hex(32)
        return hashlib.sha256(token.encode()).hexdigest()

    def dispatch(self):
        app = self.server.app
        path = urlsplit(self.path).path
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            raise Problem("仅允许同源请求", 403)
        if self.command == "GET":
            if path in ASSETS:
                asset, kind = ASSETS[path]
                if path == "/":
                    self.player()
                return self.reply(200, (STATIC / asset).read_bytes(), kind)
            if path == "/healthz":
                return self.reply(200, dict(ok=True, games=list(app.games), mode=app.mode,
                                            release=app.release.get("release", "local")))
            if path == "/api/smoke":
                return self.reply(200, app.smoke())
            if path == "/api/catalog":
                self.player()
                return self.reply(200, app.catalog())
        elif path.startswith("/api/") and path[5:] in ROUTES:
            if self.headers.get_content_type() != "application/json":
                raise Problem("请求必须使用 JSON", 415)
            size = self.headers.get("Content-Length", "")
            if not size.isascii() or not size.isdigit() or len(size) > 5 or int(size) > 16384:
                raise Problem("请求长度无效", 413)
            try:
                data = json.loads(self.rfile.read(int(size)).decode())
            except (ValueError, RecursionError):
                raise Problem("JSON 无效")
            if not isinstance(data, dict):
                raise Problem("请求应为 JSON 对象")
            return self.reply(200, app.request(self.player(), path[5:], data))
        raise Problem("找不到页面或接口", 404)

    def do_GET(self):
        try:
            self.dispatch()
        except Problem as e:
            self.reply(e.status, dict(error=str(e)))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception:
            traceback.print_exc()
            self.reply(500, dict(error="服务执行失败，请检查游戏资源及运行日志"))

    do_POST = do_GET


class LocalHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        # Skip socket.getfqdn() to avoid multi-second reverse-DNS stalls on macOS/offline hosts.
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--games", nargs="+", choices=GAMES, default=list(GAMES))
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    app = App(args.games, args.mode, args.data_dir)
    with LocalHTTPServer((args.host, args.port), Handler) as server:
        server.app = app
        print(f"PlayLemma http://{args.host}:{server.server_port}  {args.mode}  {', '.join(app.games)}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
