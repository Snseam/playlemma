"""GD108 single-deal referee. The website accepts action indices, never model code."""

from collections import OrderedDict
from contextlib import closing, contextmanager
import json
import os
import re
import secrets
import sqlite3
from threading import Lock
from time import time

from projects.guandan.cards import show
from projects.guandan.game import RULES, deal
from .arena import Problem, check, digest, encode
from . import gd_policy, store

API = "/arena/gd/v1"
DAY = 86400
STEP = 60
MAX_STEPS = 512  # At most three passes per non-pass, using at most 108 cards.
SCHEMA = """
CREATE TABLE IF NOT EXISTS bots(
 id INTEGER PRIMARY KEY, token TEXT NOT NULL UNIQUE, name TEXT, version TEXT,
 public INTEGER, research INTEGER, training INTEGER, created REAL, revoked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS models(version TEXT PRIMARY KEY, model TEXT);
CREATE TABLE IF NOT EXISTS releases(
 generation INTEGER PRIMARY KEY, version TEXT REFERENCES models(version), previous TEXT,
 reason TEXT, created REAL, round_id INTEGER);
CREATE TABLE IF NOT EXISTS deals(
 seed INTEGER PRIMARY KEY, hands TEXT NOT NULL UNIQUE, purpose TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS games(
 seq INTEGER PRIMARY KEY, id TEXT UNIQUE, owner INTEGER REFERENCES bots(id),
 mode TEXT, practice INTEGER, seat INTEGER, level INTEGER, seed INTEGER REFERENCES deals(seed),
 generation INTEGER REFERENCES releases(generation), created REAL, deadline REAL, status TEXT,
 moves TEXT DEFAULT '[]', net INTEGER, last_revision INTEGER, last_index INTEGER,
 finished REAL, finish_seq INTEGER UNIQUE);
CREATE UNIQUE INDEX IF NOT EXISTS one_gd_game ON games(owner) WHERE status='active';
CREATE INDEX IF NOT EXISTS gd_owner ON games(owner,mode,practice);
CREATE INDEX IF NOT EXISTS gd_time ON games(created);
CREATE TABLE IF NOT EXISTS rounds(
 id INTEGER PRIMARY KEY, generation INTEGER, reason TEXT, status TEXT, started REAL,
 ended REAL, plan TEXT, report TEXT, win_delta REAL, net_delta REAL);
"""


@contextmanager
def transaction(home, write=True):
    with closing(sqlite3.connect(home / "gd.sqlite3", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with db:
            yield db


def initialize(home):
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = home / "gd.sqlite3"
    if not path.exists():
        path.touch(mode=0o600)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
    with transaction(home) as db:
        if not current(db):
            model = gd_policy.baseline()
            gd_policy.validate(model)
            key = store.digest(model)
            db.execute("INSERT INTO models VALUES(?,?)", (key, encode(model)))
            db.execute("INSERT INTO releases VALUES(0,?,NULL,'V2',?,NULL)", (key, time()))


def current(db):
    return db.execute("SELECT * FROM releases ORDER BY generation DESC LIMIT 1").fetchone()


def model_for(db, version):
    model = json.loads(db.execute("SELECT model FROM models WHERE version=?", (version,)).fetchone()[0])
    if store.digest(model) != version:
        raise ValueError("GD model digest mismatch")
    gd_policy.validate(model)
    return model


def reserve(db, purpose, level):
    for _ in range(32):
        seed = secrets.randbits(62)
        state = deal(seed, level)
        signature = store.digest(sorted(state.hands))
        if db.execute("INSERT OR IGNORE INTO deals VALUES(?,?,?)", (seed, signature, purpose)).rowcount:
            return seed
    raise ValueError("cannot allocate a fresh GD deal")


def move_view(move):
    if move is not None:
        return dict(
            cards=show(move.cards), kind=move.kind, rank=move.rank, pair=move.pair, label=move.label()
        )


def frame(obs):
    return dict(
        seat=obs.seat,
        hand=show(obs.hand),
        counts=list(obs.counts),
        level=obs.level,
        target=move_view(obs.target),
        leader=obs.leader,
        order=list(obs.order),
        history=[dict(seat=s, **move_view(m)) for s, m in obs.history],
        actions=[dict(index=i, **move_view(m)) for i, m in enumerate(obs.moves)],
    )


def seats(game):
    seat = game["seat"]
    return [seat] if game["mode"] == "solo" else [seat, seat ^ 2]


def replay(seed, level, moves):
    state = deal(seed, level)
    for index in moves:
        state = state.play(index)
    return state


def get_game(db, owner, mid):
    check(isinstance(mid, str) and len(mid) == 32, "无效局号", 404)
    row = db.execute(
        """SELECT g.*,r.version FROM games g JOIN releases r USING(generation)
                        WHERE g.id=? AND g.owner=?""",
        (mid, owner),
    ).fetchone()
    check(row is not None, "找不到战局", 404)
    return row


def authenticate(db, token):
    bot = db.execute("SELECT id FROM bots WHERE token=? AND NOT revoked", (digest(token),)).fetchone()
    check(bot is not None, "无效凭据", 401)
    return bot["id"]


def recheck(db, token, game):
    """Validate the deal's release, not the newest release, after work outside SQLite."""
    uid = authenticate(db, token)
    check(uid == game["owner"], "无效凭据", 401)
    latest = get_game(db, uid, game["id"])
    pinned = ("seq", "seed", "level", "mode", "seat", "practice", "generation", "version")
    check(all(latest[key] == game[key] for key in pinned), "对局信息已更新", 409)
    if latest != game and latest["status"] == "active":
        # Legitimate races append moves or publish a ready turn without an AI play.
        before, after = json.loads(game["moves"]), json.loads(latest["moves"])
        ready = (
            game["deadline"] is None
            and latest["deadline"] is not None
            and game["last_revision"] == latest["last_revision"]
            and game["last_index"] == latest["last_index"]
        )
        check(after[: len(before)] == before and (len(after) > len(before) or ready), "回合已更新", 409)
    return latest


def identifier(value):
    check(
        isinstance(value, str) and re.fullmatch(r"[\w. +@-]{1,32}", value) and value.strip(),
        "名称和版本限 1 到 32 个常用字符",
    )
    return value.strip()


class Arena:
    def __init__(self, home, daily_limit=None):
        self.home = home
        self.limit = (
            int(os.environ.get("PLAYLEMMA_GD_DAILY", "240")) if daily_limit is None else daily_limit
        )
        if type(self.limit) is not int or not 1 <= self.limit <= 2400:
            raise ValueError("invalid GD daily limit")
        initialize(home)
        self.cache = OrderedDict()
        self.cache_lock = Lock()

    def board(self):
        with transaction(self.home, False) as db:
            active = current(db)
            board = db.execute(
                """
                SELECT b.name,b.version,g.mode,r.version AS champion,count(*) AS games,
                       sum(CASE WHEN g.net>0 THEN 1 ELSE 0 END) AS wins,sum(g.net) AS net
                FROM games g JOIN bots b ON g.owner=b.id JOIN releases r USING(generation)
                WHERE b.public AND NOT g.practice AND g.created>=?
                  AND g.status IN ('complete','resigned','timeout')
                GROUP BY b.id,g.mode,r.version ORDER BY games DESC,net DESC LIMIT 100
            """,
                (time() - 30 * DAY,),
            )
            rounds = db.execute(
                """SELECT id,reason,status,win_delta,net_delta FROM rounds
                                   ORDER BY id DESC LIMIT 12"""
            )
            return dict(
                game="guandan",
                rules=RULES,
                champion=active["version"],
                generation=active["generation"],
                daily_limit=self.limit,
                board=list(map(dict, board)),
                rounds=list(map(dict, rounds)),
            )

    def register(self, db, data):
        check(set(data) <= {"name", "version", "public", "research", "training"})
        flags = [data.get(k, False) for k in ("public", "research", "training")]
        check(all(type(v) is bool for v in flags) and (not flags[2] or flags[1]), "训练须同时授权研究")
        token = secrets.token_urlsafe(32)
        db.execute(
            """INSERT INTO bots(token,name,version,public,research,training,created)
                      VALUES(?,?,?,?,?,?,?)""",
            (
                digest(token),
                identifier(data.get("name")),
                identifier(data.get("version")),
                *flags,
                time(),
            ),
        )
        return dict(token=token, daily_limit=self.limit)

    def start(self, db, uid, data):
        check(set(data) <= {"game", "rules", "mode", "practice"})
        check(data.get("game") == "guandan" and data.get("rules") == RULES, "赛道或规则不匹配")
        mode, practice = data.get("mode"), data.get("practice", True)
        check(mode in ("solo", "team") and type(practice) is bool)
        old = db.execute("SELECT * FROM games WHERE owner=? AND status='active'", (uid,)).fetchone()
        if old:
            check(old["mode"] == mode and old["practice"] == practice, "已有活跃桌", 409)
            return get_game(db, uid, old["id"]), False
        recent = time() - DAY
        check(
            db.execute(
                "SELECT count(*) FROM games WHERE owner=? AND created>?", (uid, recent)
            ).fetchone()[0]
            < self.limit,
            "已达掼蛋当日限额",
            429,
        )
        check(
            db.execute("SELECT count(*) FROM games WHERE created>?", (recent,)).fetchone()[0] < 2400
            and db.execute("SELECT count(*) FROM games WHERE status='active'").fetchone()[0] < 32,
            "当前桌数已满",
            429,
        )
        n = db.execute(
            "SELECT count(*) FROM games WHERE owner=? AND mode=? AND practice=?", (uid, mode, practice)
        ).fetchone()[0]
        level = 2 + n % 13
        seat = n % (2 if mode == "team" else 4)
        mid = secrets.token_hex(16)
        seed = reserve(db, "arena:" + mid, level)
        # A NULL deadline on an active game means the platform owes a turn.
        # A restart can finish the opening without exposing its first AI seat.
        db.execute(
            """INSERT INTO games(id,owner,mode,practice,seat,level,seed,generation,
                   created,deadline,status) VALUES(?,?,?,?,?,?,?,?,?,NULL,'active')""",
            (
                mid,
                uid,
                mode,
                practice,
                seat,
                level,
                seed,
                current(db)["generation"],
                time(),
            ),
        )
        return get_game(db, uid, mid), True

    def request(self, method, action, token, data):
        check(type(data) is dict)
        if method == "GET" and action == "board":
            return self.board()
        check(
            method == "POST"
            and action in ("register", "start", "state", "move", "resign", "revoke", "withdraw"),
            "找不到接口",
            404,
        )
        move = None
        with transaction(self.home) as db:
            if action == "register":
                return self.register(db, data)
            uid = authenticate(db, token)
            if action in ("revoke", "withdraw"):
                check(not data)
                db.execute(
                    "UPDATE bots SET public=0,research=0,training=0,revoked=? WHERE id=?",
                    (action == "revoke", uid),
                )
                if action == "revoke":
                    db.execute(
                        """UPDATE games SET status='resigned',net=-3,finished=?
                                  WHERE owner=? AND status='active'""",
                        (time(), uid),
                    )
                return dict(withdrawn=True, revoked=action == "revoke")
            now = time()
            db.execute(
                """UPDATE games SET status='timeout',net=-3,finished=?
                          WHERE status='active' AND deadline<?""",
                (now, now),
            )
            # An abandoned crash recovery must not consume an open table forever.
            db.execute(
                """UPDATE games SET status='platform_error',finished=?
                   WHERE status='active' AND deadline IS NULL AND created<?""",
                (now, now - DAY),
            )
            if action == "start":
                game, _ = self.start(db, uid, data)
            else:
                game = get_game(db, uid, data.get("id"))
                if action == "move":
                    rev, index = data.get("revision"), data.get("index")
                    check(
                        set(data) == {"id", "revision", "index"}
                        and type(rev) is int
                        and 0 <= rev <= MAX_STEPS
                        and type(index) is int
                        and index >= 0
                    )
                    move = rev, index
                elif action == "resign" and game["status"] == "active":
                    db.execute(
                        "UPDATE games SET status='resigned',net=-3,finished=? WHERE id=?",
                        (time(), game["id"]),
                    )
                    game = get_game(db, uid, game["id"])
        return self._respond(token, game, move)

    def _state(self, game, trace):
        # Both the key and the referee State are immutable. No lock across a replay.
        with self.cache_lock:
            cached = self.cache.get(game["id"])
            if cached and cached[0] == (game["seed"], game["level"], game["moves"]):
                self.cache.move_to_end(game["id"])
                return cached[1]
        return replay(game["seed"], game["level"], trace)

    def _remember(self, game, state):
        key = game["seed"], game["level"], game["moves"]
        with self.cache_lock:
            self.cache[game["id"]] = (key, state)
            self.cache.move_to_end(game["id"])
            if len(self.cache) > 64:
                self.cache.popitem(last=False)

    def _advance(self, game, state, trace):
        with transaction(self.home, False) as db:
            model = model_for(db, game["version"])
        while state.turn is not None and state.turn not in seats(game):
            choice = gd_policy.choose(state.observe(), model)
            state = state.play(choice)
            trace.append(choice)
        return state

    def _respond(self, token, game, move):
        state = None
        while True:
            trace = json.loads(game["moves"])
            revision = len(trace)
            status = game["status"]
            if move and move[0] == game["last_revision"]:
                check(move[1] == game["last_index"], "已提交不同动作", 409)
                move = None
            if status not in ("active", "complete"):
                return self._view(game, revision)

            submit = status == "active" and move is not None
            pending = status == "active" and game["deadline"] is None
            if submit:
                check(not pending and move[0] == revision, "回合已更新", 409)
            turn = net = None
            try:
                if state is None:
                    state = self._state(game, trace)
                if submit:
                    check(state.turn in seats(game) and move[1] < len(state.actions()), "非法动作", 409)
                    state = state.play(move[1])
                    trace.append(move[1])
                elif status == "active":
                    if pending:
                        state = self._advance(game, state, trace)
                    if state.turn is None:
                        status, net = "complete", state.scores[game["seat"]]
                    elif state.turn in seats(game):
                        turn = frame(state.observe())
                    else:
                        raise ValueError("unexpected GD platform turn")
            except (Problem, sqlite3.Error):
                raise
            except Exception:
                if status != "active":
                    raise
                status, submit = "platform_error", False

            write = submit or pending or status != game["status"]
            with transaction(self.home, write) as db:
                latest = recheck(db, token, game)
                # Row equality includes the entire move prefix, receipt, deadline and status.
                # Under BEGIN IMMEDIATE nobody can change them between this check and UPDATE.
                if latest != game:
                    game, state = latest, None
                    continue
                if submit:
                    # Persist one legal client action and suspend its clock before AI work.
                    # /state, /start and a retry can all resume this exact position.
                    db.execute(
                        """UPDATE games SET moves=?,last_revision=?,last_index=?,deadline=NULL
                           WHERE id=?""",
                        (encode(trace), *move, game["id"]),
                    )
                elif write:
                    now = time()
                    db.execute(
                        """UPDATE games SET status=?,moves=?,net=?,deadline=?,finished=?,
                           finish_seq=CASE WHEN ?='complete' THEN
                            (SELECT coalesce(max(finish_seq),0)+1 FROM games) END WHERE id=?""",
                        (
                            status,
                            encode(trace),
                            net,
                            now + STEP if status == "active" else None,
                            None if status == "active" else now,
                            status,
                            game["id"],
                        ),
                    )
                if write:
                    game = get_game(db, game["owner"], game["id"])
            if submit:
                move = None
                continue
            if status == "active":
                self._remember(game, state)
            return self._view(game, len(trace), state, turn)

    @staticmethod
    def _view(game, revision, state=None, turn=None):
        result = None
        if game["status"] == "complete":
            result = dict(
                order=list(state.order), scores=list(state.scores), net=game["net"], win=game["net"] > 0
            )
        return dict(
            id=game["id"],
            game="guandan",
            rules=RULES,
            status=game["status"],
            mode=game["mode"],
            practice=bool(game["practice"]),
            level=game["level"],
            revision=revision,
            champion=game["version"],
            seats=seats(game),
            result=result,
            turn=turn,
        )
