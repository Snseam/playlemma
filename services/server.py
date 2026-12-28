"""PlayLemma HTTP server for local use or behind a trusted HTTPS proxy."""
import argparse
import hashlib
import hmac
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
from threading import BoundedSemaphore
import traceback
from urllib.parse import urlsplit

from .app import App, GAMES, MODES, Problem, encode


STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/prof.svg": ("prof.svg", "image/svg+xml")}
ROUTES = {"start", "state", "play", "choose", "analyze", "review", "history", "lessons", "grade"}
MAX_REQUESTS = 16


def session_key(directory):
    path = directory / ".play-session.key"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
            raise ValueError("会话密钥必须是仅服务用户可读写的普通文件")
        key = path.read_bytes()
        if len(key) != 32:
            raise ValueError("会话密钥损坏，请恢复原文件")
        return key
    with os.fdopen(fd, "wb") as stream:
        key = secrets.token_bytes(32)
        stream.write(key)
    return key


class Proxy:
    """Only the configured public authority is valid, even for loopback requests."""
    cookie = "__Secure-playlemma-play"

    def __init__(self, origin, directory):
        match = re.fullmatch(r"https://([0-9.]+):8443", origin)
        if not match:
            raise ValueError("--origin 必须是 https://<IPv4>:8443，不能含路径")
        self.host = f"{IPv4Address(match[1])}:8443"
        self.origin = origin
        self.key = session_key(directory)

    def check(self, headers, method):
        if headers.get_all("Host") != [self.host]:
            raise Problem("未配置的站点", 403)
        origins = headers.get_all("Origin", [])
        if (origins or method == "POST") and origins != [self.origin]:
            raise Problem("仅允许同源请求", 403)

    def sign(self, token):
        message = f"{self.origin}/{token}".encode("ascii")
        return token + "." + hmac.digest(self.key, message, "sha256").hex()

    def valid(self, value):
        return (re.fullmatch(r"[a-f0-9]{64}\.[a-f0-9]{64}", value) is not None
                and hmac.compare_digest(value, self.sign(value[:64])))


class Handler(BaseHTTPRequestHandler):
    server_version = "PlayLemma/1"

    def setup(self):
        super().setup()
        self.proxy = getattr(self.server, "proxy", None)
        self.cookie_name = self.proxy.cookie if self.proxy else "playlemma"
        self.connection.settimeout(5 if self.proxy else 30)

    def log_message(self, *args):
        if not self.proxy:
            super().log_message(*args)

    def reply(self, status, result, kind="application/json"):
        body = result if isinstance(result, bytes) else encode(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if getattr(self, "new_token", None):
            scope = "Path=/play/; Secure" if self.proxy else "Path=/"
            self.send_header("Set-Cookie", f"{self.cookie_name}={self.new_token}; {scope}; "
                             "HttpOnly; SameSite=Strict; Max-Age=31536000")
        self.end_headers()
        self.wfile.write(body)

    def player(self):
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except CookieError:
            pass
        token = jar[self.cookie_name].value if self.cookie_name in jar else ""
        valid = self.proxy.valid(token) if self.proxy else re.fullmatch("[a-f0-9]{64}", token)
        if not valid:
            token = secrets.token_hex(32)
            if self.proxy:
                token = self.proxy.sign(token)
            self.new_token = token
        return hashlib.sha256(token.encode()).hexdigest()

    def dispatch(self):
        app = self.server.app
        path = self.path.partition("?")[0]
        origin = self.headers.get("Origin")
        if self.proxy:
            self.proxy.check(self.headers, self.command)
        elif origin and urlsplit(origin).netloc != self.headers.get("Host"):
            raise Problem("仅允许同源请求", 403)
        if self.command == "GET":
            # Cross-site navigation may omit a Strict cookie. Defer issuance
            # until the page makes its same-origin catalog request.
            if path in ("/", "/api/catalog") and not (
                    self.proxy and self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.player()
            if path in ASSETS:
                asset, kind = ASSETS[path]
                return self.reply(200, (STATIC / asset).read_bytes(), kind)
            if path == "/healthz":
                return self.reply(200, dict(ok=True, games=list(app.games), mode=app.mode,
                                            release=app.release.get("release", "local")))
            if path == "/api/smoke" and not self.proxy:
                return self.reply(200, app.smoke())
            if path == "/api/catalog":
                catalog = app.catalog()
                if self.proxy:
                    catalog["proxy"] = True
                return self.reply(200, catalog)
        elif path.startswith("/api/") and path[5:] in ROUTES:
            if self.headers.get_content_type() != "application/json":
                raise Problem("请求必须使用 JSON", 415)
            sizes = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or len(sizes) != 1
                    or not re.fullmatch("[0-9]{1,5}", sizes[0]) or int(sizes[0]) > 16384):
                raise Problem("请求长度无效", 413)
            size = int(sizes[0])
            body = self.rfile.read(size)
            if len(body) != size:
                raise Problem("请求体不完整")
            try:
                data = json.loads(body.decode())
                encode(data).encode()  # Reject non-finite numbers and unpaired surrogates.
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
            if not self.proxy:
                traceback.print_exc()
                return self.reply(500, dict(error="服务执行失败，请检查游戏资源及运行日志"))
            self.reply(500, dict(error="服务暂时不可用，请稍后重试"))

    do_POST = do_GET


class LocalHTTPServer(ThreadingHTTPServer):
    def __init__(self, address, app, *, origin=None):
        if origin is not None and address[0] != "127.0.0.1":
            raise ValueError("代理模式只允许监听 127.0.0.1")
        self.app = app
        self.proxy = Proxy(origin, app.db.parent) if origin is not None else None
        self.capacity = BoundedSemaphore(MAX_REQUESTS)
        super().__init__(address, Handler)

    def server_bind(self):
        # Skip socket.getfqdn() to avoid multi-second reverse-DNS stalls on macOS/offline hosts.
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port

    def process_request(self, request, address):
        if not self.capacity.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.capacity.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.capacity.release()

    def handle_error(self, request, client_address):
        if not self.proxy:
            super().handle_error(request, client_address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--origin", help="受信反向代理的外部源 https://<IPv4>:8443，挂载在 /play/")
    parser.add_argument("--games", nargs="+", choices=GAMES, default=list(GAMES))
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    app = App(args.games, args.mode, args.data_dir)
    try:
        server = LocalHTTPServer((args.host, args.port), app, origin=args.origin)
    except ValueError as exc:
        parser.error(str(exc))
    with server:
        print(f"PlayLemma http://{args.host}:{server.server_port}  {args.mode}  {', '.join(app.games)}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
