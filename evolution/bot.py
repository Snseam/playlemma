"""Self-hosted PP45 example. Download this one file and replace choose()."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


def choose(turn):
    """Your model gets this seat's hand, public history and legal actions only."""
    return min(turn["actions"], key=lambda a: (-len(a["cards"]), a["rank"]))["index"]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, url, token=""):
        parts = urlsplit(url)
        loopback = parts.hostname in ("127.0.0.1", "localhost", "::1")
        if not (parts.scheme == "https" or (parts.scheme == "http" and loopback)):
            raise ValueError("仅回环地址允许 HTTP，远程服务请使用 HTTPS")
        if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("无效服务地址")
        self.url = url.rstrip("/") + "/arena/v1/"
        self.token = token
        self.opener = build_opener(NoRedirect(), ProxyHandler({} if loopback else None))

    def call(self, path, data=None):
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        body = json.dumps(data).encode() if data is not None else None
        req = Request(self.url + path, body, headers)
        for attempt in range(3):
            try:
                with self.opener.open(req, timeout=40) as response:
                    body_bytes = response.read(2_000_001)
                    if len(body_bytes) > 2_000_000:
                        raise ValueError("对手响应过大")
                    return json.loads(body_bytes)
            except HTTPError as error:
                detail = json.loads(error.read(4096)).get("error", "请求失败")
                raise RuntimeError(f"HTTP {error.code} {detail}") from None
            except (URLError, ConnectionError, TimeoutError):
                if path == "register" or attempt == 2:
                    raise
                time.sleep(.2 * (attempt + 1))

    def play(self, mid, policy=choose):
        path = "matches/" + mid
        while True:
            turn = self.call(path)
            if turn["type"] == "result":
                return turn
            self.call(path + "/actions", dict(turn_id=turn["turn_id"], revision=turn["revision"],
                                              index=policy(turn)))

    def run(self, command, practice, wait, policy=choose):
        deadline = time.monotonic() + wait
        while True:
            me = self.call("me")
            for g in me["games"]:
                if g["status"] == "playing":
                    if g["practice"] != practice:
                        raise RuntimeError("进行中对局的练习设置不同")
                    return self.play(g["id"], policy)
                if g["status"] != "pending":
                    continue
                if (command == "watch") == (g["source"] == "platform"):
                    if g["practice"] != practice:
                        raise RuntimeError("待确认挑战的练习设置不同")
                    return self.accept(g, me["version"], policy)
                raise RuntimeError("已有其他待确认挑战，请到网页确认或拒绝")
            if command == "play":
                g = self.call("challenges", dict(idempotency_key=secrets.token_hex(16),
                                                  practice=practice, version=me["version"]))
                return self.accept(g, me["version"], policy)
            if not me["settings"]["invites"]:
                raise RuntimeError("尚未登记接受平台邀约")
            if time.monotonic() >= deadline:
                raise RuntimeError("等待结束，未收到邀约")
            time.sleep(2)

    def accept(self, g, version, policy):
        self.call("challenges/" + g["id"] + "/accept", {"version": version, "rules": "qsai2_pp45_v1"})
        return self.play(g["id"], policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play", "watch", "register", "me", "revoke"), nargs="?", default="play")
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--token-file", type=Path, help="注册时写入新文件，之后从同一文件读取。也可用 ARENA_TOKEN")
    parser.add_argument("--name", default="示例牌手")
    parser.add_argument("--version", default="greedy-1")
    parser.add_argument("--speed", choices=("fast", "slow"), default="fast")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--daily-limit", type=int, default=20)
    parser.add_argument("--wait", type=int, default=300)
    for flag in ("public", "research", "training", "invites", "experimental", "practice"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if not 1 <= args.games <= 100 or args.wait < 0 or (args.practice and args.command != "play"):
        parser.error("局数须为 1–100，等待秒数不可为负，练习仅适用于 play")
    path = args.token_file
    token = ((path.read_text().strip() if path.exists() else "") if path else os.getenv("ARENA_TOKEN", ""))
    client = Client(args.url, token)
    if not token:
        if args.command in ("me", "revoke") or (args.command == "register" and not path):
            parser.error("请用 --token-file 指定凭据文件")
        registration = dict(name=args.name, version=args.version, public=args.public,
                            research=args.research, training=args.training, speed=args.speed,
                            daily_limit=args.daily_limit, experimental=args.experimental,
                            invites=args.invites or args.command == "watch")
        result = client.call("register", registration)
        client.token = result.pop("token")
        if path:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(client.token + "\n")
        else:
            print("本次临时注册，不保存凭据。使用 --token-file 可续接。", file=sys.stderr)
        if args.command == "register":
            print(json.dumps(result, ensure_ascii=False))
            return
    elif args.command == "register":
        parser.error("已有凭据，请换新文件注册其他版本")
    if args.command in ("me", "revoke"):
        print(json.dumps(client.call(args.command, {} if args.command == "revoke" else None), ensure_ascii=False))
        return
    for _ in range(args.games):
        result = client.run(args.command, args.practice, args.wait)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
