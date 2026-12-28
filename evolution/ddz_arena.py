"""Single-seat DDZ54 referee. Only the acting View crosses the referee boundary."""

from collections import OrderedDict
from contextlib import closing, contextmanager
import json
import os
import secrets
import sqlite3
from threading import Lock
from time import time

from projects.doudizhu.rules import VERSION as RULES, cards, deal, settle
from . import ddz_policy, store
from .arena import Problem, check, digest, encode
from .gd_arena import authenticate, current, get_game, identifier

API = "/arena/ddz/v1"
DAY = 86400
STEP = 60
MAX_STEPS = 3 + 3 * 54  # Three calls, then at most two passes per nonempty play.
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
 mode TEXT CHECK(mode='solo'), practice INTEGER, seat INTEGER, seed INTEGER REFERENCES deals(seed),
 generation INTEGER REFERENCES releases(generation), created REAL, deadline REAL, status TEXT,
 moves TEXT DEFAULT '[]', net INTEGER, last_revision INTEGER, last_index INTEGER,
 finished REAL, finish_seq INTEGER UNIQUE);
CREATE UNIQUE INDEX IF NOT EXISTS one_ddz_game ON games(owner) WHERE status='active';
CREATE INDEX IF NOT EXISTS ddz_owner ON games(owner,mode,practice);
CREATE INDEX IF NOT EXISTS ddz_time ON games(created);
CREATE TABLE IF NOT EXISTS rounds(
 id INTEGER PRIMARY KEY, generation INTEGER, reason TEXT, status TEXT, started REAL,
 ended REAL, plan TEXT, report TEXT, win_delta REAL, net_delta REAL);
"""


@contextmanager
def transaction(home, write=True):
    with closing(sqlite3.connect(home / "ddz.sqlite3", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with db:
            yield db


def initialize(home):
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = home / "ddz.sqlite3"
    if not path.exists():
        path.touch(mode=0o600)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
    with transaction(home) as db:
        if not current(db):
            model = ddz_policy.baseline()
            ddz_policy.validate(model)
            key = store.digest(model)
            db.execute("INSERT INTO models VALUES(?,?)", (key, encode(model)))
            db.execute("INSERT INTO releases VALUES(0,?,NULL,'V4.1',?,NULL)", (key, time()))


def model_for(db, version):
    row = db.execute("SELECT model FROM models WHERE version=?", (version,)).fetchone()
    if not row or store.digest(model := json.loads(row["model"])) != version:
        raise ValueError("DDZ model missing or digest mismatch")
    ddz_policy.validate(model)
    return model


def reserve(db, purpose):
    for _ in range(32):
        seed = secrets.randbits(62)
        # The three hands determine the bottom. Reject rotated copies across all purposes.
        signature = store.digest(sorted(deal(seed).hands))
        if db.execute("INSERT OR IGNORE INTO deals VALUES(?,?,?)", (seed, signature, purpose)).rowcount:
            return seed
    raise ValueError("cannot allocate a fresh DDZ deal")


def move_view(move):
    if move is not None:
        return dict(kind=move.kind, rank=move.rank, cards=cards(move.cards), label=move.label)


def frame(view):
    return dict(
        seat=view.seat,
        hand=cards(view.hand),
        counts=list(view.counts),
        landlord=view.landlord,
        bottom=cards(view.bottom) if view.landlord is not None else [],
        bid=view.bid,
        target=move_view(view.target),
        leader=view.leader,
        history=[dict(seat=s, **move_view(m)) for s, m in view.history],
        actions=[dict(index=i, **move_view(m)) for i, m in enumerate(view.actions)],
    )


def replay(seed, moves):
    state = deal(seed)
    for index in moves:
        state = state.step(index)
    return state


def recheck(db, token, game):
    """Reject a changed owner, release or rewritten history after unlocked work."""
    uid = authenticate(db, token)
    check(uid == game["owner"], "无效凭据", 401)
    latest = get_game(db, uid, game["id"])
    pinned = ("seq", "seed", "mode", "seat", "practice", "generation", "version")
    check(all(latest[k] == game[k] for k in pinned), "对局信息已更新", 409)
    if latest != game and latest["status"] == "active":
        before, after = json.loads(game["moves"]), json.loads(latest["moves"])
        # A client may win the bid and lead immediately, with no intervening AI move.
        ready = (
            game["deadline"] is None
            and latest["deadline"] is not None
            and game["last_revision"] == latest["last_revision"]
            and game["last_index"] == latest["last_index"]
        )
        check(after[:len(before)] == before and (len(after) > len(before) or ready), "回合已更新", 409)
    return latest


class Arena:
    def __init__(self, home, daily_limit=None):
        self.home = home
        self.limit = int(os.environ.get("PLAYLEMMA_DDZ_DAILY", "240")) if daily_limit is None else daily_limit
        if type(self.limit) is not int or not 1 <= self.limit <= 2400:
            raise ValueError("invalid DDZ daily limit")
        initialize(home)
        self.cache = OrderedDict()
        self.cache_lock = Lock()

    def board(self):
        with transaction(self.home, False) as db:
            active = current(db)
            board = db.execute(
                """SELECT b.name,b.version,g.mode,r.version AS champion,count(*) AS games,
                       sum(CASE WHEN g.net>0 THEN 1 ELSE 0 END) AS wins,
                       sum(CASE WHEN g.net=0 THEN 1 ELSE 0 END) AS draws,
                       sum(g.status!='complete') AS forfeits,coalesce(sum(g.net),0) AS net
                   FROM games g JOIN bots b ON g.owner=b.id JOIN releases r USING(generation)
                   WHERE b.public AND NOT g.practice AND g.created>=?
                     AND g.status IN ('complete','resigned','timeout')
                   GROUP BY b.id,g.mode,r.version ORDER BY games DESC,net DESC LIMIT 100""",
                (time() - 30 * DAY,),
            )
            rounds = db.execute(
                """SELECT id,reason,status,win_delta,net_delta FROM rounds
                   ORDER BY id DESC LIMIT 12"""
            )
            return dict(
                game="doudizhu", rules=RULES, champion=active["version"], generation=active["generation"],
                daily_limit=self.limit, board=list(map(dict, board)), rounds=list(map(dict, rounds)),
            )

    def register(self, db, data):
        check(set(data) <= {"name", "version", "public", "research", "training"})
        flags = [data.get(k, False) for k in ("public", "research", "training")]
        check(all(type(v) is bool for v in flags) and (not flags[2] or flags[1]), "训练须同时授权研究")
        token = secrets.token_urlsafe(32)
        db.execute(
            """INSERT INTO bots(token,name,version,public,research,training,created)
               VALUES(?,?,?,?,?,?,?)""",
            (digest(token), identifier(data.get("name")), identifier(data.get("version")), *flags, time()),
        )
        return dict(token=token, daily_limit=self.limit)

    def start(self, db, uid, data):
        check(set(data) <= {"game", "rules", "mode", "practice"})
        check(data.get("game") == "doudizhu" and data.get("rules") == RULES, "赛道或规则不匹配")
        practice = data.get("practice", True)
        check(data.get("mode") == "solo" and type(practice) is bool, "斗地主仅开放单座 solo")
        old = db.execute("SELECT * FROM games WHERE owner=? AND status='active'", (uid,)).fetchone()
        if old:
            check(old["practice"] == practice, "已有活跃桌", 409)
            return get_game(db, uid, old["id"])
        recent = time() - DAY
        total, owned = db.execute(
            "SELECT count(*),coalesce(sum(owner=?),0) FROM games WHERE created>?", (uid, recent)
        ).fetchone()
        check(owned < self.limit, "已达斗地主当日限额", 429)
        check(
            total < 2400 and db.execute("SELECT count(*) FROM games WHERE status='active'").fetchone()[0] < 32,
            "当前桌数已满", 429,
        )
        seat = db.execute(
            "SELECT count(*) % 3 FROM games WHERE owner=? AND mode='solo' AND practice=?", (uid, practice)
        ).fetchone()[0]
        mid = secrets.token_hex(16)
        seed = reserve(db, "arena:" + mid)
        # NULL means the platform owes a turn. A restart can safely resume the opening.
        db.execute(
            """INSERT INTO games(id,owner,mode,practice,seat,seed,generation,created,deadline,status)
               VALUES(?,?,'solo',?,?,?,?,?,NULL,'active')""",
            (mid, uid, practice, seat, seed, current(db)["generation"], time()),
        )
        return get_game(db, uid, mid)

    def request(self, method, action, token, data):
        check(type(data) is dict)
        if method == "GET" and action == "board":
            return self.board()
        check(
            method == "POST"
            and action in ("register", "start", "state", "move", "resign", "revoke", "withdraw"),
            "找不到接口", 404,
        )
        move = None
        with transaction(self.home) as db:
            if action == "register":
                return self.register(db, data)
            check(isinstance(token, str), "无效凭据", 401)
            uid = authenticate(db, token)
            if action in ("revoke", "withdraw"):
                check(not data)
                db.execute(
                    "UPDATE bots SET public=0,research=0,training=0,revoked=? WHERE id=?",
                    (action == "revoke", uid),
                )
                if action == "revoke":
                    db.execute(
                        """UPDATE games SET status='resigned',finished=?
                           WHERE owner=? AND status='active'""", (time(), uid),
                    )
                return dict(withdrawn=True, revoked=action == "revoke")
            now = time()
            db.execute(
                """UPDATE games SET status='timeout',finished=?
                   WHERE status='active' AND deadline<?""", (now, now),
            )
            db.execute(
                """UPDATE games SET status='platform_error',finished=?
                   WHERE status='active' AND deadline IS NULL AND created<?""", (now, now - DAY),
            )
            if action == "start":
                game = self.start(db, uid, data)
            else:
                game = get_game(db, uid, data.get("id"))
                if action == "move":
                    rev, index = data.get("revision"), data.get("index")
                    check(
                        set(data) == {"id", "revision", "index"}
                        and type(rev) is int and 0 <= rev <= MAX_STEPS
                        and type(index) is int and index >= 0
                    )
                    move = rev, index
                else:
                    check(set(data) == {"id"})
                    if action == "resign" and game["status"] == "active":
                        db.execute(
                            "UPDATE games SET status='resigned',finished=? WHERE id=?", (now, game["id"]),
                        )
                        game = get_game(db, uid, game["id"])
        return self._respond(token, game, move)

    def _state(self, game, trace):
        with self.cache_lock:
            cached = self.cache.get(game["id"])
            if cached and cached[:2] == (game["seed"], game["moves"]):
                self.cache.move_to_end(game["id"])
                return cached[2]
        return replay(game["seed"], trace)

    def _remember(self, game, state):
        with self.cache_lock:
            self.cache[game["id"]] = (game["seed"], game["moves"], state)
            self.cache.move_to_end(game["id"])
            if len(self.cache) > 64:
                self.cache.popitem(last=False)

    def _advance(self, game, state, trace):
        if state.turn is None or state.turn == game["seat"]:
            return state
        with transaction(self.home, False) as db:
            model = model_for(db, game["version"])
        while state.turn is not None and state.turn != game["seat"]:
            choice = ddz_policy.choose(state.actor(), model)
            state = state.step(choice)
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
                    check(state.turn == game["seat"] and move[1] < len(state.actions()), "非法动作", 409)
                    state = state.step(move[1])
                    trace.append(move[1])
                elif status == "active":
                    if pending:
                        state = self._advance(game, state, trace)
                    if state.turn is None:
                        status, net = "complete", settle(state)["scores"][game["seat"]]
                    elif state.turn == game["seat"]:
                        turn = frame(state.actor())
                    else:
                        raise ValueError("unexpected DDZ platform turn")
            except (Problem, sqlite3.Error):
                raise
            except Exception:
                if status != "active":
                    raise
                status, submit = "platform_error", False

            write = submit or pending or status != game["status"]
            with transaction(self.home, write) as db:
                latest = recheck(db, token, game)
                if latest != game:
                    game, state = latest, None
                    continue
                if submit:
                    # Acknowledge the client action durably before any platform inference.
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
                        (status, encode(trace), net, now + STEP if status == "active" else None,
                         None if status == "active" else now, status, game["id"]),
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
                winner=state.winner, landlord=state.landlord, bid=state.bid,
                scores=settle(state)["scores"], net=game["net"],
                draw=state.landlord is None, win=game["net"] > 0,
            )
        return dict(
            id=game["id"], game="doudizhu", rules=RULES, status=game["status"],
            mode="solo", practice=bool(game["practice"]), revision=revision,
            champion=game["version"], seats=[game["seat"]], result=result, turn=turn,
        )
