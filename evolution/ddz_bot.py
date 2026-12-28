"""斗地主单座擂台示例客户端。Python 3.10+，只需标准库。修改 choose(turn) 即可更换策略。"""
import argparse
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


def choose(turn):
    """按大牌数量叫分。出牌时先走长牌，同张数优先小牌。"""
    actions = turn["actions"]
    if actions[0]["kind"] == "bid":
        high = sum(card in ("2", "小王", "大王") for card in turn["hand"])
        ceiling = min(3, max(0, high - 1))
        return max((a for a in actions if a["rank"] <= ceiling), key=lambda a: a["rank"])["index"]
    return min(actions, key=lambda a: (-len(a["cards"]), a["rank"]))["index"]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class UncertainReply(RuntimeError):
    """The request may already have been applied."""


def canonical_origin(url):
    if not re.fullmatch(r"https?://(?:[a-zA-Z0-9.-]+|\[[a-fA-F0-9:]+\])(?::[0-9]{1,5})?/?", url):
        raise ValueError("--url 只接受站点源，不能包含路径、凭据、参数或片段")
    parts = urlsplit(url)
    if not parts.hostname or parts.port == 0:
        raise ValueError("无效的站点地址")
    if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("仅本机回环地址允许 HTTP，远程服务请使用 HTTPS")
    return url.rstrip("/").lower()


def error_detail(error, token):
    try:
        detail = json.loads(error.read(4096)).get("error")
    except (ValueError, AttributeError, OSError, HTTPException):
        detail = None
    if not isinstance(detail, str):
        return "请求失败"
    if token:
        detail = detail.replace(token, "[已隐藏]")
    return "".join(c for c in detail if c.isprintable())[:200]


class Client:
    def __init__(self, url, token=""):
        self.origin = canonical_origin(url)
        self.token = token
        self.opener = build_opener(NoRedirect(), ProxyHandler({} if self.origin.startswith("http:") else None))
        self.next_request = 0.0

    def call(self, path, data=None):
        if path not in ("board", "register", "start", "state", "move", "resign", "withdraw", "revoke"):
            raise ValueError("未知的擂台接口")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if path not in ("board", "register"):
            if not self.token:
                raise ValueError("请先注册")
            headers["Authorization"] = "Bearer " + self.token
        body = None if path == "board" else json.dumps(data or {}).encode()
        request = Request(self.origin + "/arena/ddz/v1/" + path, body, headers)
        for attempt in range(3):
            # Every request, including registration, polling and retries, shares this clock.
            delay = self.next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_request = time.monotonic() + .21
            try:
                with self.opener.open(request, timeout=15) as response:
                    raw = response.read(4_000_001)
                    if len(raw) > 4_000_000:
                        raise RuntimeError("擂台响应过大")
                    result = json.loads(raw)
                    if not isinstance(result, dict):
                        raise ValueError()
                    return result
            except HTTPError as error:
                with error:
                    detail = error_detail(error, self.token)
                    if error.code == 429:
                        retry = error.headers.get("Retry-After", "")
                        seconds = int(retry) if re.fullmatch(r"[0-9]{1,8}", retry) else 2 ** attempt
                        if attempt < 2 and seconds <= 10:
                            time.sleep(seconds)
                            continue
                        raise RuntimeError(f"HTTP 429 {detail}，请至少等待 {seconds} 秒再试") from None
                    if error.code == 409 and path == "move":
                        raise UncertainReply("动作版本已变化") from None
                    raise RuntimeError(f"HTTP {error.code} {detail}") from None
            except (OSError, HTTPException, ValueError):
                # Only reads are safe to repeat blindly. A lost /start reply must not open a second game.
                if path in ("board", "state") and attempt < 2:
                    time.sleep(.5 * (attempt + 1))
                    continue
                raise UncertainReply(f"/{path} 超时或响应异常，结果未知，请先核对战局或注册状态") from None

    def play(self, mode="solo", practice=True, policy=choose):
        if mode != "solo" or type(practice) is not bool:
            raise ValueError("斗地主仅支持单座 solo，practice 须为布尔值")
        game = self.call("start", dict(game="doudizhu", rules="DDZ54-call-v1", mode=mode, practice=practice))
        match = {"id": game["id"]}
        last_turn = time.monotonic()
        while game["status"] == "active":
            turn = game["turn"]
            if turn is None:
                if time.monotonic() - last_turn > 60:
                    raise RuntimeError("等待出牌回合超时，已停止查询")
                game = self.call("state", match)
                continue
            last_turn = time.monotonic()
            legal = {a["index"] for a in turn["actions"]}
            index = policy(turn)
            if type(index) is not int or index not in legal:
                raise ValueError("choose(turn) 必须返回本手合法动作的整数 index")
            move = dict(match, revision=game["revision"], index=index)
            try:
                game = self.call("move", move)
            except UncertainReply:
                # Reconcile a lost reply before retrying the same revision once.
                game = self.call("state", match)
                if game["status"] == "active" and game["revision"] == move["revision"]:
                    game = self.call("move", move)
        return game


def read_credentials(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise ValueError("凭据文件不能是符号链接")
    with os.fdopen(os.open(path, flags), "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("请使用独立的普通凭据文件")
        if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError("凭据须归当前用户所有，请将文件权限设为 0600")
        try:
            saved = json.loads(f.read(16384))
        except ValueError:
            raise ValueError("凭据文件损坏，请另选文件注册") from None
        if not isinstance(saved, dict) or not isinstance(saved.get("registration"), dict):
            raise ValueError("凭据文件格式无效")
        return saved


def authenticate(client, path, command, registration):
    try:
        saved = read_credentials(path)
    except FileNotFoundError:
        if command not in ("play", "register"):
            raise ValueError("找不到已有凭据，请检查 --token-file") from None
        registration = dict(registration, name=registration["name"] or "示例牌手",
                            version=registration["version"] or "greedy-1")
        # Reserve a private file before registering. Never overwrite an existing identity.
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            try:
                result = client.call("register", registration)
                saved = dict(game="doudizhu", origin=client.origin,
                             registration=registration, token=result.get("token"))
                if not valid_token(saved["token"]):
                    raise ValueError("注册未返回有效凭据")
                json.dump(saved, f)
                f.flush()
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    else:
        if command == "register":
            raise ValueError("文件中已有身份，请换用新的 --token-file 注册")
        if saved.get("game") != "doudizhu":
            raise ValueError("请使用斗地主专用凭据")
        if saved.get("origin") != client.origin:
            raise ValueError("凭据属于其他站点，请检查 --url 或另选 --token-file")
        if not valid_token(saved.get("token")):
            raise ValueError("凭据文件无效")
        for key, value in registration.items():
            if value and saved["registration"].get(key) != value:
                raise ValueError("注册资料或授权与已有身份不同，请另选 --token-file")
    client.token = saved["token"]


def valid_token(value):
    return isinstance(value, str) and re.fullmatch(r"[!-~]{1,4096}", value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play", "register", "resign", "withdraw", "revoke"), nargs="?", default="play")
    parser.add_argument("--url", default="http://127.0.0.1:8787", help="擂台站点源")
    parser.add_argument("--token-file", type=Path, default=Path.home() / ".doudizhu-bot.json",
                        help="凭据文件，默认 ~/.doudizhu-bot.json。不同站点、版本或授权请分开保存")
    parser.add_argument("--name", help="注册昵称")
    parser.add_argument("--version", help="策略版本")
    parser.add_argument("--public", action="store_true", help="首次注册时允许公开挑战战绩")
    parser.add_argument("--research", action="store_true", help="首次注册时允许研究使用")
    parser.add_argument("--training", action="store_true", help="首次注册时另行允许训练，须同时允许研究")
    parser.add_argument("--mode", choices=("solo",), default="solo", help="仅开放单座")
    parser.add_argument("--games", type=int, default=1, help="连续对局数，默认 1")
    parser.add_argument("--challenge", action="store_true", help="挑战主力，默认只打私密练习")
    parser.add_argument("--id", help="resign 要认输的对局编号")
    args = parser.parse_args(argv)
    if args.games < 1 or (args.training and not args.research):
        parser.error("局数必须为正，--training 需同时指定 --research")
    if args.command == "resign" and not args.id:
        parser.error("认输需指定 --id")
    client = Client(args.url)
    path = args.token_file.expanduser()
    registration = dict(name=args.name, version=args.version, public=args.public,
                        research=args.research, training=args.training)
    authenticate(client, path, args.command, registration)
    if args.command == "register":
        print("已注册，凭据已保存在本机。")
    elif args.command == "withdraw":
        client.call("withdraw", {})
        print("已撤回公开、研究与训练授权，凭据仍可使用。重新授权请另选凭据文件注册。")
    elif args.command == "revoke":
        client.call("revoke", {})
        path.unlink()
        print("已撤销凭据并移除本地文件。")
    elif args.command == "resign":
        client.call("resign", {"id": args.id})
        print("已提交认输。")
    else:
        for _ in range(args.games):
            game = client.play(args.mode, practice=not args.challenge)
            result = game["result"] or {}
            summary = dict(id=game["id"], mode=args.mode, practice=not args.challenge,
                           status=game["status"], win=result.get("win"), draw=result.get("draw"),
                           net=result.get("net"))
            print(json.dumps(summary, ensure_ascii=False).replace(client.token, "[已隐藏]"), flush=True)
            if game["status"] != "complete":
                break


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
