"""Single-host, pull-only PP45 arena. No model callbacks or uploaded code."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from urllib.parse import parse_qs, urlsplit

from pp45.engine import deal, show
from pp45.player import View
from . import RULES
from .store import reserve


ROOT = Path(__file__).parent
API = "/arena/v1"
ROOM_API = "/arena/v2"
GD_API = "/arena/gd/v1"
DDZ_API = "/arena/ddz/v1"
CLOCKS = {"fast": (5, 60), "slow": (30, 300)}  # step and cumulative seconds per seat
DAY = 86400
TTL = 300
MAX_DAILY = 100
MAX_OPEN = 32
MAX_GAMES = 2000  # server-wide rolling day
PENALTIES = ("timeout", "invalid", "forfeit")
ACTIVE = ("pending", "playing")
ASSETS = {"/": ("static/index.html", "text/html"),
          "/doudizhu/": ("static/ddz.html", "text/html"),
          "/doudizhu/ddz.css": ("static/ddz.css", "text/css"),
          "/doudizhu/ddz.js": ("static/ddz.js", "text/javascript"),
          "/doudizhu/guide": ("DDZ_ARENA.md", "text/plain"),
          "/doudizhu/bot.py": ("ddz_bot.py", "text/plain"),
          "/guandan/": ("static/gd.html", "text/html"),
          "/guandan/gd.css": ("static/gd.css", "text/css"),
          "/guandan/gd.js": ("static/gd.js", "text/javascript"),
          "/guandan/guide": ("GD_ARENA.md", "text/plain"),
          "/guandan/bot.py": ("gd_bot.py", "text/plain"),
          "/arena.css": ("static/arena.css", "text/css"),
          "/arena.js": ("static/arena.js", "text/javascript"),
          "/bot.py": ("bot.py", "text/plain"), "/ARENA.md": ("ARENA.md", "text/plain")}
SCHEMA = """
CREATE TABLE IF NOT EXISTS bots(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, model TEXT NOT NULL, token_hash TEXT UNIQUE,
  created REAL, expires REAL, settings TEXT);
CREATE TABLE IF NOT EXISTS games(
  id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES bots(id), idem TEXT,
  source TEXT, created REAL, status TEXT, data TEXT, deal_key TEXT UNIQUE,
  delivered INTEGER DEFAULT 0, retry REAL DEFAULT 0, UNIQUE(owner,idem));
CREATE UNIQUE INDEX IF NOT EXISTS one_table ON games(owner) WHERE status IN ('pending','playing');
CREATE INDEX IF NOT EXISTS recent ON games(created);
CREATE INDEX IF NOT EXISTS todo ON games(delivered, retry, status);
CREATE TABLE IF NOT EXISTS receipts(
  game TEXT REFERENCES games(id), revision INTEGER, answer TEXT, receipt TEXT,
  PRIMARY KEY(game,revision));
"""


class Problem(Exception):
    def __init__(self, code, message, **details):
        self.code = code
        self.details = details
        super().__init__(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def check(ok, message="参数无效", code=400, **details):
    if not ok:
        raise Problem(code, message, **details)


def unique_fields(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), "JSON 字段重复")
    return result


def move_data(move):
    if move is not None:
        return dict(kind=move.kind, cards=show(move.cards), rank=move.rank)


def frame(s, seat, initial_codes=None):
    """Strict projection. Never enumerate opposing actions in a client frame."""
    mine = s.winner is None and s.turn == seat
    actions = [dict(index=i, **move_data(m)) for i, m in enumerate(s.actions())] if mine else []
    result = dict(seat=seat, revision=len(s.history), actor=s.turn if s.winner is None else None,
                view=dict(hand=show(s.hands[seat]), counts=list(map(len, s.hands)),
                          bombs_by_seat=list(s.bombs), target=move_data(s.target),
                          history=[[p, m.kind, show(m.cards), m.rank] for p, m in s.history]),
                actions=actions)
    if initial_codes is not None:
        from .room_cards import project_codes
        project_codes(result, s, initial_codes)
    return result


def action_hash(actions):
    return digest(encode([move_data(m) for m in actions]))


def rebuild(g, frames=None):
    codes = None
    if "hand_no" in g:
        from . import room_cards
        variant = room_cards.BY_RULES.get(g["rules"])
        check(variant, "房间规则版本不一致", 409)
        s = room_cards.deal(variant, g["seed"], g["first"])
        if frames is not None:
            codes = room_cards.draw(variant, g["seed"])[g["seat"]]
    else:
        check(g["rules"] == RULES, "规则版本不一致", 409)
        s = deal(g["seed"])
    for step in g["steps"]:
        actions = s.actions()
        check(s.winner is None and step["hash"] == action_hash(actions)
              and 0 <= step["index"] < len(actions), "回放校验失败", 409)
        if "hand_no" in g:
            check(step["seat"] == s.turn and step["move"] == move_data(actions[step["index"]]),
                  "动作语义不一致", 409)
        if frames is not None:
            f = frame(s, g["seat"], codes)
            if s.turn == g["seat"]:
                f["choice"] = step["index"]
            f["elapsed_ms"] = step["elapsed_ms"]
            frames.append(f)
        s = s.play(actions[step["index"]])
    if frames is not None:
        frames.append(frame(s, g["seat"], codes))
    if g["status"] == "complete":
        check(s.winner == g["winner"] and list(s.scores) == g["scores"], "回放结算不一致", 409)
    return s


def play(g, s, index, elapsed):
    actions = s.actions()
    g["steps"].append(dict(index=index, hash=action_hash(actions), elapsed_ms=round(elapsed * 1000)))
    g["used"][s.turn] += elapsed
    s = s.play(actions[index])
    if s.winner is not None:
        g.update(status="complete", winner=s.winner, scores=list(s.scores),
                 left=list(map(len, s.hands)), bombs=list(s.bombs))
    else:
        start_clock(g, s.turn)
    return s


def start_clock(g, actor):
    step, total = CLOCKS[g["speed"]]
    budget = min(step, total - g["used"][actor])
    g.update(actor=actor, wall=time.time(), mono=time.monotonic(), budget=budget)


def elapsed(g):
    delta = time.monotonic() - g["mono"]
    # Both clocks continue across a process restart on the same host. Quarantine
    # a reboot, sleep or wall clock discontinuity instead of inventing a loss.
    if delta < 0 or abs(time.time() - g["wall"] - delta) > 2:
        return None
    return delta


def expire(g):
    if g["status"] == "pending" and time.time() >= g["expires"]:
        g["status"] = "expired"
    elif g["status"] == "playing":
        duration = elapsed(g)
        if duration is None:
            g["status"] = "disputed"
        elif duration >= g["budget"]:
            g["status"] = "timeout" if g["actor"] == g["seat"] else "platform_error"


def summary(g):
    keys = ("id", "source", "status", "created", "expires", "version", "speed", "rules",
            "experimental", "practice", "seat", "first", "winner", "scores", "left", "bombs",
            "ended", "public", "research", "training", "model", "review")
    result = {key: g[key] for key in keys if key in g}
    result.update(challenge_id=g["id"], game="pp45", protocol="arena-v1")
    if "seed" in g:
        result.update(match_id=g["id"], revision=len(g["steps"]),
                      used_ms=[round(t * 1000) for t in g["used"]])
        if g["status"] not in ACTIVE:
            result.update(type="result", discipline=g["status"] if g["status"] in PENALTIES else None,
                          scores=g.get("scores"), winner=g.get("winner"))
        if g["status"] == "complete":
            seat = g["seat"]
            bonus = 10 * (g["bombs"][seat] - g["bombs"][1 - seat])
            result.update(net=g["scores"][seat], win=g["winner"] == seat,
                          bomb_points=bonus, base_points=g["scores"][seat] - bonus)
    return result


def observation(g):
    p = 1 - g["seat"]
    natural = g["status"] == "complete"
    research = g["research"] and not g["practice"]
    event = dict(id=g["id"], version=g["version"], status=g["status"],
                 win=g["winner"] == p if natural else None,
                 net=g["scores"][p] if natural else None,
                 opponent="remote-" + g["owner"], experimental=g["experimental"],
                 research=research, training=research and g["training"],
                 speed=g["speed"], practice=g["practice"], rules=g["rules"])
    if "peak_ms" in g:
        event["latency_ms"] = g["peak_ms"]
    if research and natural:
        rebuild(g)
        event.update(seed=g["seed"], moves=[m["index"] for m in g["steps"]], seat=p)
    return event


def row_game(row):
    check(row is not None, "找不到这场挑战", 404)
    return json.loads(row["data"])


def save(db, g):
    if g["status"] not in ACTIVE:
        g.setdefault("ended", time.time())
    db.execute("UPDATE games SET status=?, data=? WHERE id=?", (g["status"], encode(g), g["id"]))


def available(settings, now):
    start, end = settings["start_hour"], settings["end_hour"]
    hour = time.gmtime(now).tm_hour
    return start <= hour < end if start < end else (hour >= start or hour < end)


DEFAULTS = dict(public=False, research=False, training=False, invites=False, experimental=False,
                speed="fast", daily_limit=20, start_hour=0, end_hour=24, cooldown=3600)


def preferences(data):
    check(data.keys() <= DEFAULTS.keys(), "报名字段不支持")
    prefs = DEFAULTS | data
    for key, default in DEFAULTS.items():
        check(type(prefs[key]) is type(default), "报名参数类型无效")
    check(prefs["speed"] in CLOCKS and 1 <= prefs["daily_limit"] <= MAX_DAILY
          and 0 <= prefs["start_hour"] < 24 and 1 <= prefs["end_hour"] <= 24
          and prefs["start_hour"] != prefs["end_hour"] and 60 <= prefs["cooldown"] <= DAY,
          "时段、档位或额度无效")
    check(not prefs["training"] or prefs["research"], "训练授权需同时允许研究分析")
    return prefs


class Arena:
    def __init__(self, home: Path):
        from .rooms import Rooms, ROOM_SCHEMA
        self.home = home
        folder = home / "arena"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / "private.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self.transaction() as db:
            db.executescript(SCHEMA + ROOM_SCHEMA)
        self.rooms = Rooms(self)
        self.policies = {}
        self.locks = [threading.Lock() for _ in range(64)]

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def register(self, data):
        name, model = data.get("name"), data.get("version")
        for text in (name, model):
            check(isinstance(text, str) and re.fullmatch(r"[\w.\-]{1,32}", text),
                  "昵称和版本限 1–32 个中英文、数字、点、横线或下划线")
        prefs = preferences({k: v for k, v in data.items() if k not in ("name", "version")})
        now, token, uid = time.time(), secrets.token_urlsafe(32), secrets.token_hex(12)
        with self.transaction() as db:
            count = db.execute("SELECT count(*) FROM bots WHERE created>?", (now - DAY,)).fetchone()[0]
            check(count < 200, "当日注册已满", 429)
            db.execute("INSERT INTO bots VALUES(?,?,?,?,?,?,?)",
                       (uid, name, model, digest(token), now, now + DAY, encode(prefs)))
        return dict(token=token, expires=now + DAY, name=name, version=model, settings=prefs)

    @staticmethod
    def authenticate(db, token):
        check(isinstance(token, str) and re.fullmatch(r"[\w-]{43}", token, re.ASCII), "需要参赛凭据", 401)
        bot = db.execute("SELECT * FROM bots WHERE token_hash=? AND expires>?",
                         (digest(token), time.time())).fetchone()
        check(bot, "凭据无效或已过期", 401)
        return bot

    @staticmethod
    def get(db, uid, mid):
        return row_game(db.execute("SELECT data FROM games WHERE owner=? AND id=?", (uid, mid)).fetchone())

    @staticmethod
    def capacity(db, uid, now, daily_limit, units):
        # Both protocols reserve capacity under the same BEGIN IMMEDIATE.
        for table in ("games", "rooms"):
            check(not db.execute(f"SELECT 1 FROM {table} WHERE owner=? AND status IN ('pending','playing')",
                                 (uid,)).fetchone(), "已有待确认或进行中的挑战", 409)
        recent = db.execute("""SELECT coalesce(sum(cost),0),coalesce(sum(cost*(owner=?)),0)
            FROM (SELECT owner,1 AS cost FROM games WHERE created>?
                  UNION ALL SELECT owner,units FROM rooms WHERE created>?)""",
                            (uid, now - DAY, now - DAY)).fetchone()
        opened = sum(db.execute(f"SELECT count(*) FROM {table} WHERE status IN ('pending','playing')").fetchone()[0]
                     for table in ("games", "rooms"))
        check(recent[1] + units <= daily_limit and recent[0] + units <= MAX_GAMES and opened < MAX_OPEN,
              "对局额度不足，连庄房按整房局数预留", 429)

    def create(self, db, bot, source, key, practice=False):
        uid, now = bot["id"], time.time()
        prefs = json.loads(bot["settings"])
        old = db.execute("SELECT data FROM games WHERE owner=? AND idem=?", (uid, key)).fetchone()
        if old:
            g = row_game(old)
            check(g["practice"] == practice and g["source"] == source, "幂等键已用于不同请求", 409)
            return g
        check(bot["expires"] > now + 2 * CLOCKS[prefs["speed"]][1], "凭据即将到期", 403)
        check(available(prefs, now), "当前不在报名时段内", 409)
        self.capacity(db, uid, now, prefs["daily_limit"], 1)
        mid = secrets.token_hex(16)
        g = dict(id=mid, owner=uid, source=source, status="pending", created=now, rules=RULES,
                 model=bot["model"], expires=now + TTL, practice=practice, **prefs)
        if practice:
            g.update(public=False, research=False, training=False)
        db.execute("INSERT INTO games(id,owner,idem,source,created,status,data) VALUES(?,?,?,?,?,?,?)",
                   (mid, uid, key, source, now, g["status"], encode(g)))
        return g

    def invite(self, limit):
        check(type(limit) is int and 0 <= limit <= MAX_GAMES)
        invitations = []
        now = time.time()
        with self.transaction() as db:
            self.sweep(db, invitations_only=True)
            rows = db.execute("""SELECT b.*, count(g.id) AS n,
                max(CASE WHEN source='platform' THEN g.created END) AS last_invite
                FROM bots b LEFT JOIN games g ON b.id=g.owner
                WHERE b.expires>? AND b.token_hash IS NOT NULL GROUP BY b.id
                ORDER BY n, last_invite, b.created""", (now,))
            for bot in rows:
                if len(invitations) >= limit:
                    break
                prefs = json.loads(bot["settings"])
                if not prefs["invites"] or now - (bot["last_invite"] or 0) < prefs["cooldown"]:
                    continue
                try:
                    g = self.create(db, bot, "platform", "invite:" + secrets.token_hex(16))
                except Problem:
                    continue
                invitations.append(dict(challenge_id=g["id"], expires=g["expires"]))
        return dict(count=len(invitations), invitations=invitations)

    def accept(self, db, bot, g):
        if "seed" in g:
            return
        check(g["status"] == "pending" and g["expires"] > time.time(), "挑战已失效", 409)
        prefs = json.loads(bot["settings"])
        check(available(prefs, time.time()) and bot["expires"] > time.time() + 2 * CLOCKS[g["speed"]][1],
              "已离开报名时段或凭据即将到期", 409)
        # Balance seat and initiative jointly, never reuse or reverse a deal.
        groups = {(p, first): 0 for p in (0, 1) for first in (0, 1)}
        for row in db.execute("SELECT data FROM games WHERE owner=? AND deal_key IS NOT NULL", (bot["id"],)):
            old = row_game(row)
            if old["speed"] == g["speed"] and old["practice"] == g["practice"]:
                groups[old["seat"], old["first"]] += 1
        seat, first = secrets.choice([k for k in groups if groups[k] == min(groups.values())])
        for _ in range(128):
            seed = secrets.randbits(62)
            s = deal(seed)
            if s.turn != first:
                continue
            fingerprint = digest(encode(sorted(s.hands)))
            if db.execute("SELECT 1 FROM games WHERE deal_key=?", (fingerprint,)).fetchone():
                continue
            try:
                # The random allocation tag is unrelated to the public match id.
                reserve(self.home, "arena:" + secrets.token_hex(16), 1, [seed])
            except ValueError as exc:
                if str(exc) not in ("historical deal overlap", "duplicate seed or initial hands"):
                    raise
                continue
            break
        else:
            raise Problem(503, "暂无可用新牌，请稍后重试")
        from evolution.runtime import match_policy
        version, choose = match_policy(self.home, g["id"], g["experimental"])
        self.policies[g["id"]] = choose
        g.update(status="playing", version=version, seed=seed, seat=seat, first=first,
                 steps=[], used=[0., 0.])
        start_clock(g, s.turn)
        db.execute("UPDATE games SET deal_key=? WHERE id=?", (fingerprint, g["id"]))
        save(db, g)

    def submit(self, db, g, body):
        check(set(body) == {"turn_id", "revision", "index"}, "须提交回合、版本和动作编号")
        revision, answer = body["revision"], body["index"]
        check(type(revision) is int and 0 <= revision <= 100 and body["turn_id"] == f"t-{revision}",
              "回合标识无效", 409)
        old = db.execute("SELECT * FROM receipts WHERE game=? AND revision=?",
                         (g["id"], revision)).fetchone()
        if old:
            check(old["answer"] == encode(answer), "该回合已提交其他动作", 409)
            return json.loads(old["receipt"])
        check(g["status"] == "playing" and g["actor"] == g["seat"] and revision == len(g["steps"]),
              "不是本座的当前回合", 409)
        duration = elapsed(g)
        if duration is None or duration >= g["budget"]:
            g["status"] = "disputed" if duration is None else "timeout"
        else:
            s = rebuild(g)
            if type(answer) is not int or not 0 <= answer < len(s.actions()):
                g["status"] = "invalid"
            else:
                play(g, s, answer, duration)
        save(db, g)
        receipt = dict(match_id=g["id"], turn_id=body["turn_id"], revision=revision,
                       accepted=len(g["steps"]) > revision, status=g["status"])
        db.execute("INSERT INTO receipts VALUES(?,?,?,?)",
                   (g["id"], revision, encode(answer), encode(receipt)))
        return receipt

    def advance(self, uid, mid):
        # The client's receipt and the next actor are already durable. Inference
        # runs outside SQLite; a second process must still win the revision check.
        with self.locks[int(mid, 16) % len(self.locks)]:
            with self.transaction() as db:
                g = self.get(db, uid, mid)
            if g["status"] != "playing" or g["actor"] == g["seat"]:
                return
            revision = len(g["steps"])
            expire(g)
            if g["status"] == "playing":
                try:
                    s = rebuild(g)
                    choose = self.policies.get(mid)
                    if choose is None:
                        from evolution.runtime import load_policy
                        choose = self.policies[mid] = load_policy(self.home, g["version"])
                    view = View.from_state(s)
                    before = time.perf_counter()
                    index = choose(view)
                    g["peak_ms"] = max(g.get("peak_ms", 0), (time.perf_counter() - before) * 1000)
                    duration = elapsed(g)
                    if duration is None:
                        g["status"] = "disputed"
                    elif type(index) is not int or not 0 <= index < len(view.actions):
                        g["status"] = "platform_invalid"
                    elif duration >= g["budget"]:
                        g["status"] = "platform_error"
                    else:
                        play(g, s, index, duration)
                except ValueError as exc:
                    g["status"] = "platform_invalid" if str(exc) == "illegal platform action" else "platform_error"
                except Exception:
                    g["status"] = "platform_error"
            with self.transaction() as db:
                current = self.get(db, uid, mid)
                if current["status"] == "playing" and len(current["steps"]) == revision:
                    save(db, g)

    def sweep(self, db, *, invitations_only=False, restarting=False):
        self.rooms.sweep(db, restarting=restarting, invitations_only=invitations_only)
        for row in db.execute("SELECT data FROM games WHERE status IN ('playing','pending')").fetchall():
            g = row_game(row)
            if invitations_only and g["status"] != "pending":
                continue
            expire(g)
            if restarting and g["status"] == "timeout":
                # The server was unavailable during some of this clock.
                g["status"] = "disputed"
            if g["status"] == "expired" and g["source"] == "platform":
                db.execute("UPDATE bots SET settings=json_set(settings,'$.invites',json('false')) WHERE id=?",
                           (g["owner"],))
            if g["status"] not in ACTIVE:
                save(db, g)

    def recover(self):
        with self.transaction() as db:
            self.sweep(db, restarting=True)
            games = db.execute("SELECT owner,id FROM games WHERE status='playing'").fetchall()
            rooms = db.execute("SELECT owner,id FROM rooms WHERE status='playing'").fetchall()
        for uid, mid in games:
            self.advance(uid, mid)
        for uid, mid in rooms:
            self.rooms.advance(uid, mid)
        self.flush()

    def flush(self):
        # A crash between observe and acknowledgement may redeliver the SAME id.
        # The runtime's idempotent insert is the second half of this outbox.
        for _ in range(MAX_OPEN):
            with self.transaction() as db:
                row = db.execute("""SELECT data FROM games WHERE delivered=0 AND retry<=?
                    AND status IN ('complete','timeout','invalid','forfeit','platform_error','platform_invalid','disputed')
                    ORDER BY created LIMIT 1""", (time.time(),)).fetchone()
                if not row:
                    return
                g = row_game(row)
                db.execute("UPDATE games SET retry=? WHERE id=?", (time.time() + 60, g["id"]))
            self.policies.pop(g["id"], None)
            try:
                from evolution.runtime import observe
                observe(self.home, observation(g))
            except Exception:
                continue  # retain in outbox, never disclose runtime exceptions to clients
            with self.transaction() as db:
                db.execute("UPDATE games SET delivered=1 WHERE id=?", (g["id"],))

    def tick(self):
        with self.transaction() as db:
            self.sweep(db)
        self.flush()

    def settings(self, db, bot, data, revoke):
        prefs = json.loads(bot["settings"])
        new = preferences(prefs | data)
        if revoke:
            new.update(invites=False, public=False, research=False, training=False)
            db.execute("UPDATE bots SET token_hash=NULL WHERE id=?", (bot["id"],))
        db.execute("UPDATE bots SET settings=? WHERE id=?", (encode(new), bot["id"]))
        self.rooms.settings(db, bot["id"], revoke)
        rows = db.execute("SELECT data FROM games WHERE owner=?", (bot["id"],)).fetchall()
        if any(prefs[k] and not new[k] for k in ("training", "research")):
            from evolution.runtime import restrict
            restrict(self.home, [row_game(r)["id"] for r in rows], new["research"])
        for row in rows:
            g = row_game(row)
            if g["status"] == "pending":
                g["status"] = "cancelled"
            if revoke and g["status"] == "playing":
                g["status"] = "forfeit"
            # Opt-in only applies to future challenges. Opt-out also hides existing
            # results and removes permissions from records not yet delivered.
            for field in ("public", "research", "training"):
                g[field] = g[field] and new[field]
            save(db, g)
        return dict(revoked=revoke, settings=new)

    def board(self, db):
        groups, reports = {}, []
        start = time.time() - 30 * DAY
        rows = db.execute("""SELECT games.data,bots.name FROM games JOIN bots ON games.owner=bots.id
            WHERE games.created>=? AND games.deal_key IS NOT NULL AND json_extract(data,'$.public')=1
            ORDER BY games.created DESC""", (start,))
        for row in rows:
            g = row_game(row)
            if g["practice"] or not g["public"]:
                continue
            status = g["status"]
            meta = dict(name=row["name"], model=g["model"], version=g["version"], speed=g["speed"],
                        experimental=g["experimental"])
            key = (g["owner"], g["version"], g["speed"], g["experimental"])
            item = groups.setdefault(key, dict(**meta, committed=0, complete=0, wins=0, penalties=0,
                                               timeout=0, invalid=0, forfeit=0, interrupted=0, net=0))
            item["committed"] += 1
            if status == "playing":
                continue
            natural = status == "complete"
            win = g["seat"] == g["winner"] if natural else None
            net = g["scores"][g["seat"]] if natural else None
            if natural:
                item["complete"] += 1
                item["wins"] += int(win)
                item["net"] += net
            elif status in PENALTIES:
                item["penalties"] += 1
                item[status] += 1
            else:
                item["interrupted"] += 1
            reports.append(dict(**meta, ended=g["ended"], status=status, win=win, net=net))
        for item in groups.values():
            scored = item["complete"] + item["penalties"]
            item.update(scored=scored, win_rate=item["wins"] / scored if scored else None,
                        conservative_net=item["net"] - 60 * item["penalties"], small=scored < 10)
        entries = sorted(groups.values(), key=lambda x: (x["speed"], x["version"], x["experimental"],
                         x["small"], -(x["win_rate"] if x["scored"] else -1), -x["scored"]))
        from evolution.runtime import status as release_status
        from evolution.status import public
        champion = release_status(self.home)["champion"]
        return dict(game="pp45", rules=RULES, champion=champion, since=start, clocks=CLOCKS,
                    league=public(self.home), standings=entries,
                    reports=sorted(reports, key=lambda r: -r["ended"])[:50])

    def request(self, method, path, token="", data=None, after=0):
        data = {} if data is None else data
        check(isinstance(data, dict))
        if (method, path) == ("POST", "register"):
            return self.register(data)
        if (method, path) == ("GET", "board"):
            with self.transaction() as db:
                return self.board(db)
        advance = snapshot = False
        with self.transaction() as db:
            self.sweep(db)
            bot = self.authenticate(db, token)
            uid = bot["id"]
            if (method, path) == ("GET", "me"):
                rows = db.execute("SELECT data FROM games WHERE owner=? ORDER BY created DESC LIMIT 100", (uid,))
                return dict(name=bot["name"], version=bot["model"], expires=bot["expires"],
                            settings=json.loads(bot["settings"]), games=[summary(row_game(r)) for r in rows])
            if (method, path) == ("POST", "challenges"):
                key, practice = data.get("idempotency_key"), data.get("practice", False)
                check(set(data) <= {"idempotency_key", "practice", "rules", "version", "game"}
                      and type(practice) is bool and isinstance(key, str)
                      and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key), "挑战参数或幂等键无效")
                check(data.get("rules", RULES) == RULES and data.get("game", "pp45") == "pp45"
                      and data.get("version", bot["model"]) == bot["model"], "赛道或版本不匹配", 409)
                return summary(self.create(db, bot, "client", key, practice))
            if method == "POST" and path in ("settings", "revoke"):
                check(path != "revoke" or not data)
                result = self.settings(db, bot, data, path == "revoke")
            else:
                route = re.fullmatch(r"(challenges|matches)/([a-f0-9]{32})(?:/([a-z]+))?", path)
                check(route, "找不到接口", 404)
                kind, mid, action = route.groups()
                g = self.get(db, uid, mid)
                check(kind == "challenges" or "seed" in g, "尚未开局", 409)
                if kind == "challenges" and method == "POST" and action in ("accept", "decline"):
                    check(set(data) <= {"version", "rules"} and data.get("version", g["model"]) == g["model"]
                          and data.get("rules", RULES) == RULES, "赛道或版本不匹配", 409)
                    if action == "accept":
                        self.accept(db, bot, g)
                        advance = True
                    else:
                        check(g["status"] in ("pending", "declined"), "挑战已开始或失效", 409)
                        g["status"] = "declined"
                        save(db, g)
                        if g["source"] == "platform":
                            prefs = json.loads(bot["settings"]) | {"invites": False}
                            db.execute("UPDATE bots SET settings=? WHERE id=?", (encode(prefs), uid))
                    result = summary(g)
                elif kind == "matches" and method == "POST" and action == "actions":
                    result = self.submit(db, g, data)
                    advance = True
                elif method == "GET" and kind == "matches" and action in (None, "events"):
                    snapshot = advance = True
                elif method == "GET" and kind == "matches" and action == "replay":
                    check(g["status"] not in ACTIVE, "对局期间禁止复盘", 409)
                    frames = []
                    rebuild(g, frames)
                    return dict(result=summary(g), frames=frames)
                elif method == "POST" and kind == "matches" and action in ("forfeit", "review"):
                    check(not data)
                    if action == "forfeit":
                        check(g["status"] in ("playing", "forfeit"), "对局已结束", 409)
                        g["status"] = "forfeit"
                    else:
                        check(g["status"] not in ACTIVE, "尚未结算", 409)
                        g.setdefault("review", "requested")
                    save(db, g)
                    result = summary(g)
                elif method == "GET" and kind == "challenges" and not action:
                    return summary(g)
                else:
                    raise Problem(404, "找不到接口")
        if advance:
            self.advance(uid, mid)
        self.flush()
        if snapshot:
            with self.transaction() as db:
                self.authenticate(db, token)
                g = self.get(db, uid, mid)
                expire(g)
                if g["status"] == "playing":
                    s = rebuild(g)
                    result = summary(g) | frame(s, g["seat"])
                    result.update(type="turn", turn_id=f"t-{len(s.history)}",
                                  remaining_ms=max(0, int((g["budget"] - (elapsed(g) or 0)) * 1000)))
                else:
                    save(db, g)
                    result = summary(g)
                if action == "events":
                    check(type(after) is int and 0 <= after <= len(g["steps"]), "事件游标无效", 409)
                    s = rebuild(g)
                    result["events"] = [{"seq": n, "seat": p, **move_data(m)}
                                        for n, (p, m) in enumerate(s.history, 1) if n > after]
        return result


def invite(home: Path, limit: int = 1):
    return Arena(home).invite(limit)


class Handler(BaseHTTPRequestHandler):
    server_version = "PlayLemmaArena/1"

    def log_message(self, *args):
        pass  # Never log request URLs, headers, hands or response bodies.

    def reply(self, code, value, kind="application/json"):
        payload = value if isinstance(value, bytes) else encode(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'")
        if code == 429:
            self.send_header("Retry-After", "60")
        self.end_headers()
        self.wfile.write(payload)

    def dispatch(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        check(not parsed.scheme and not parsed.netloc, "请求路径无效")
        host = self.headers.get("Host", "")
        check(host in self.server.origins, "未配置的站点", 403)
        origin = self.headers.get("Origin")
        check(not origin or origin == self.server.origins[host], "仅允许同源请求", 403)
        self.server.limit(self.client_address[0], path in {p + "/register" for p in (API, ROOM_API, GD_API, DDZ_API)})
        if self.command == "GET" and path in ASSETS:
            asset, kind = ASSETS[path]
            return self.reply(200, (ROOT / asset).read_bytes(), kind)
        gd = path.startswith(GD_API + "/")
        ddz = path.startswith(DDZ_API + "/")
        room = path.startswith(ROOM_API + "/")
        check(gd or ddz or room or path.startswith(API + "/"), "找不到接口", 404)
        after, data = 0, {}
        if parsed.query:
            query = parse_qs(parsed.query)
            check(path.endswith("/events") and set(query) == {"after"} and len(query["after"]) == 1
                  and re.fullmatch(r"[0-9]{1,3}", query["after"][0]), "事件游标无效")
            after = int(query["after"][0])
        if self.command == "POST":
            check(self.headers.get_content_type() == "application/json", "需要 JSON 请求体", 415)
            sizes = self.headers.get_all("Content-Length", [])
            check(not self.headers.get("Transfer-Encoding") and len(sizes) == 1
                  and re.fullmatch(r"[0-9]{1,4}", sizes[0]) and int(sizes[0]) <= 4096,
                  "请求体限 4096 字节", 413)
            try:
                data = json.loads(self.rfile.read(int(sizes[0])).decode(),
                                  object_pairs_hook=unique_fields if room else None)
                if room:
                    check(isinstance(data, dict), "需要 JSON 对象")
                encode(data).encode()  # reject nonfinite numbers and unpaired surrogates
            except (ValueError, RecursionError):
                raise Problem(400, "无效 JSON") from None
        auth = self.headers.get("Authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else ""
        if room:
            route = path[len(ROOM_API) + 1:]
            result = self.server.arena.rooms.request(
                self.command, route, token, data, after, self.headers.get("Idempotency-Key"))
            return self.reply(201 if self.command == "POST" and route == "rooms" else 200, result)
        if ddz:
            return self.reply(200, self.server.doudizhu().request(
                self.command, path[len(DDZ_API) + 1:], token, data))
        if gd:
            return self.reply(200, self.server.guandan().request(
                self.command, path[len(GD_API) + 1:], token, data))
        self.reply(200, self.server.arena.request(self.command, path[len(API) + 1:], token, data, after))

    def do_GET(self):
        try:
            self.dispatch()
        except Problem as e:
            self.reply(e.code, {"error": str(e), **e.details})
        except (ConnectionError, TimeoutError):
            pass
        except Exception:
            self.reply(500, {"error": "裁判暂不可用，可用原请求重试"})

    do_POST = do_GET


class Server(ThreadingHTTPServer):
    def server_bind(self):
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port

    def __init__(self, home, host="127.0.0.1", port=0, *, origin=None):
        if origin and not re.fullmatch(r"https://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?", origin):
            raise ValueError("反向代理须指定 HTTPS 源，不能含路径或凭据")
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("擂台仅绑定回环地址。公网开放须另行部署隔离、认证、限流和 TLS 网关。")
        if host == "::1":
            import socket
            self.address_family = socket.AF_INET6
        self.arena = Arena(home)
        self.capacity = threading.BoundedSemaphore(16)
        self.guard = threading.Lock()
        self.window, self.counts, self.last_tick = None, {}, 0
        super().__init__(("127.0.0.1" if host == "localhost" else host, port), Handler)
        self.arena.recover()
        suffix = f":{self.server_port}" if self.server_port != 80 else ""
        self.origins = {h + suffix:"http://" + h + suffix for h in ("127.0.0.1", "localhost", "[::1]")}
        if origin:
            self.origins[urlsplit(origin).netloc] = origin

    def guandan(self):
        from .gd_arena import Arena as Guandan
        with self.guard:
            if not hasattr(self, "_gd"):
                self._gd = Guandan(self.arena.home / "guandan")
            return self._gd

    def doudizhu(self):
        from .ddz_arena import Arena as Doudizhu
        with self.guard:
            if not hasattr(self, "_ddz"):
                self._ddz = Doudizhu(self.arena.home / "doudizhu")
            return self._ddz

    def limit(self, ip, register):
        with self.guard:
            minute = int(time.monotonic() // 60)
            if self.window != minute:
                self.window, self.counts = minute, {}
            key = (ip, register)
            self.counts[key] = self.counts.get(key, 0) + 1
            check(self.counts[key] <= (20 if register else 1200), "请求过于频繁，请稍后再试", 429)

    def process_request(self, request, address):
        if not self.capacity.acquire(blocking=False):
            return self.shutdown_request(request)
        request.settimeout(5)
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
        pass

    def service_actions(self):
        if time.monotonic() - self.last_tick >= 1:
            self.last_tick = time.monotonic()
            try:
                self.arena.tick()
            except sqlite3.OperationalError:
                pass  # next tick retries


def serve(home: Path, host: str = "127.0.0.1", port: int = 8787, *, origin=None):
    with Server(home, host, port, origin=origin) as server:
        hostname = "[::1]" if host == "::1" else host
        print(f"跑得快擂台 http://{hostname}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
