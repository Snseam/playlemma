"""Self-hosted 15/16-card example. Download this one file and replace choose()."""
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


def room_spec(version, hands, speed, cards=15):
    """Explicitly opt in to this exact private practice format."""
    if type(cards) is not int or cards not in (15, 16):
        raise ValueError("每座起手张数须为 15 或 16")
    game = f"pp{3*cards}"
    return dict(schema="room-request/1", game=game, client_version=version,
                template=f"{game}.standard@1", dealer=f"uniform{3*cards}@1",
                changes=dict(effective_bomb_points=10, shutout_extra=cards),
                format=dict(hands=hands, first_leader="uniform", next_leader="previous_finisher",
                            seats="fixed", settle="sum_net", tie="draw"),
                budget=f"pp.{speed}@1", objective="room_net", mode="practice",
                opponent=dict(selection="compatible_baseline"),
                consent=dict(public=False, replay_share=False, research=False,
                             training=False, teaching=False, experimental=False))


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
        self.rooms_url = url.rstrip("/") + "/arena/v2/"
        self.token = token
        self.opener = build_opener(NoRedirect(), ProxyHandler({} if loopback else None))

    def call(self, path, data=None, *, v2=False, key=None):
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Idempotency-Key"] = key
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        body = json.dumps(data).encode() if data is not None else None
        req = Request((self.rooms_url if v2 else self.url) + path, body, headers)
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

    def room(self, hands, policy=choose, *, cards=15):
        """Resume the matching room after a lost reply. Never accept a different format."""
        me = self.call("me", v2=True)
        spec = room_spec(me["version"], hands, me["settings"]["speed"], cards)
        active = next((r for r in me["rooms"] if r["status"] in ("pending", "playing")), None)
        if active:
            path = "rooms/" + active["room_id"]
            offer = self.call(path, v2=True)["contract"]
        else:
            offer = self.call("rooms/preview", spec, v2=True)
            if offer.get("status") != "READY":
                raise RuntimeError("请求的房规不可用")
        expected_policy = "deep" if cards == 15 else "public-16-v1"
        if (offer["request"] != spec or offer["version"] != expected_policy
                or offer["cards_per_seat"] != cards or offer["units"] != hands):
            raise RuntimeError("房规或陪练不匹配，请先查看已有房间")
        confirm = dict(client_version=me["version"], contract_hash=offer["contract_hash"])
        if not active:
            created = self.call("rooms", dict(confirm, offer_id=offer["offer_id"]),
                                v2=True, key=secrets.token_hex(16))
            if created["contract_hash"] != offer["contract_hash"]:
                raise RuntimeError("房规确认单不一致")
            path = "rooms/" + created["room_id"]
        if not active or active["status"] == "pending":
            receipt = self.call(path + "/accept", confirm, v2=True)
            if receipt["binding_id"] != offer["binding_id"]:
                raise RuntimeError("房间版本不一致")
        while True:
            turn = self.call(path, v2=True)
            if turn["binding_id"] != offer["binding_id"] or turn["contract_hash"] != offer["contract_hash"]:
                raise RuntimeError("房间版本不一致")
            if turn.get("type") == "result":
                return turn
            body = {k: turn[k] for k in ("hand_id", "turn_id", "revision", "legal_hash")}
            self.call(path + "/actions", dict(body, index=policy(turn)), v2=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play", "room", "watch", "register", "me", "revoke"), nargs="?", default="play")
    parser.add_argument("--hands", type=int, choices=(8, 10), help="room 私密连庄房的局数")
    parser.add_argument("--cards", type=int, choices=(15, 16), help="room 每座起手张数，默认 15")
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
    if (args.command == "room") != (args.hands is not None):
        parser.error("私密连庄房使用 room --hands 8 或 room --hands 10")
    if args.command != "room" and args.cards is not None:
        parser.error("--cards 只适用于 room")
    if args.command == "room" and (args.games != 1 or args.public or args.research or args.training
                                    or args.experimental or args.invites):
        parser.error("room 只打一个私密练习房，不能附加公开、研究、训练或实验设置")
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
    if args.command == "room":
        print(json.dumps(client.room(args.hands, cards=args.cards or 15), ensure_ascii=False), flush=True)
        return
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
