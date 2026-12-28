"""Refereed games and private, resumable practice. No hidden state crosses the API."""
from contextlib import closing
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import NamedTuple
import json
import os
import secrets
import sqlite3
import time


class PolicyConfig(NamedTuple):
    env: str
    table: str
    analysis: str


# Only these fixed identifiers enter SQL. Keep existing GD tables and their pins in place.
POLICIES = {
    "pp45": PolicyConfig("PLAYLEMMA_PP_CHAMPION", "pp_policies", "V12 多目标基线"),
    "guandan": PolicyConfig("PLAYLEMMA_GD_CHAMPION", "gd_policies", "V2 基线"),
    "doudizhu": PolicyConfig("PLAYLEMMA_DDZ_CHAMPION", "ddz_policies", "V4.1 教学基线"),
}
GAMES = tuple(POLICIES)
MODES = ("engine", "academy", "full")
LOCKS = {key: RLock() for key in GAMES}
SCHEMA = """
CREATE TABLE IF NOT EXISTS matches(
  id TEXT PRIMARY KEY, owner TEXT, game TEXT, rules TEXT, component TEXT,
  seed INTEGER, seat INTEGER, profile TEXT, trace TEXT, result TEXT, updated INTEGER);
CREATE INDEX IF NOT EXISTS by_player ON matches(owner, game, updated DESC);
CREATE TABLE IF NOT EXISTS rounds(
  id TEXT PRIMARY KEY, previous TEXT UNIQUE NOT NULL, context TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts(
  owner TEXT, game TEXT, lesson TEXT, objective TEXT, choice INTEGER, reason TEXT,
  feedback TEXT, updated INTEGER, component TEXT);
CREATE INDEX IF NOT EXISTS by_student ON attempts(owner, game, objective, updated DESC);
""" + "".join(f"""
CREATE TABLE IF NOT EXISTS {config.table}(
  id TEXT PRIMARY KEY, version TEXT NOT NULL, model TEXT NOT NULL);
""" for config in POLICIES.values())


class Problem(Exception):
    def __init__(self, message, status=400):
        self.status = status
        super().__init__(message)


def index(n, size):
    if type(n) is not int or not 0 <= n < size:
        raise Problem("选项不在当前可选范围内")
    return n


def option(value, choices):
    if value not in choices:
        raise Problem("该游戏不支持这项设置")
    return value


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def champion(game, *, path=None, row=None):
    """Read the publication for the catalog/new tables, or restore a table's own model."""
    try:
        if row is None:
            return game.read_champion(path) if path else None
        if row["policy_version"] is None:
            return None
        if row["game"] != game.info()["id"] or row["profile"] != "standard":
            raise ValueError("策略与牌桌不匹配")
        return game.validate_champion(dict(rules=row["rules"], version=row["policy_version"],
                                           model=json.loads(row["policy_model"])))
    except (ImportError, OSError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise Problem(f'{game.info()["name"]}标准陪练策略不可用，请检查策略快照和运行环境', 503) from exc


def choose(game, state, profile, pin):
    if pin is not None:
        return game.choose_champion(state, pin["model"])
    return game.choose(state, profile)


def checked_choice(game, state, profile, pin=None):
    choice = choose(game, state, profile, pin)
    return index(choice, len(game.actions(state)))


def replay(game, row, trace):
    """Never deserialize executable state. Refuse to replay changed action tables."""
    if game.info()["rules"] != row["rules"]:
        raise Problem("规则版本已变，请使用原版本回放这局", 409)
    state = (game.continue_game(row["seed"], json.loads(row["context"]))
             if row["context"] else game.new_game(row["seed"]))
    for seat, action, move in trace:
        legal = game.actions(state)
        if game.turn(state) != seat or action >= len(legal) or legal[action] != move:
            raise Problem("旧牌谱与当前动作表不一致，请恢复原版本", 409)
        state = game.play(state, action)
    return state


def advance(game, state, trace, seat, profile, action=None, *, pin=None):
    """Append one human action if supplied, then play up to the next human decision."""
    while (actor := game.turn(state)) is not None:
        if actor == seat:
            if action is None:
                break
            i = action
            action = None
        else:
            i = choose(game, state, profile, pin)
        if len(trace) >= 1024:
            raise Problem("本局超出允许的行动步数", 500)
        legal = game.actions(state)
        trace.append([actor, i, legal[index(i, len(legal))]])
        state = game.play(state, i)
    return state


def snapshot(game, row, state, trace):
    seat = row["seat"]
    active = game.turn(state) is not None
    result = dict(id=row["id"], game=row["game"], seat=seat, profile=row["profile"],
                  component=row["component"], revision=len(trace), view=game.view(state, seat),
                  actions=game.actions(state) if active else [],
                  result=None if active else game.result(state),
                  can_continue=not active and hasattr(game, "next_context") and game.next_context(state) is not None,
                  decisions=[dict(step=k, index=i, label=m["label"])
                             for k, (s, i, m) in enumerate(trace) if s == seat])
    if row["policy_version"] is not None:
        result["policy_version"] = row["policy_version"]
        result["view"]["prompt"] += f' 陪练版本 {row["policy_version"][:12]}。'
    return result


class App:
    def __init__(self, games, mode, data_dir):
        if not games or mode not in MODES or any(k not in GAMES for k in games):
            raise ValueError("Unknown game or service mode")
        self.mode = mode
        self.games = {k: import_module("adapters." + k) for k in games}
        root = Path(__file__).resolve().parents[1]
        path = root / "release.json"
        self.release = json.loads(path.read_text()) if path.exists() else {}
        data_dir = Path(data_dir)
        data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = data_dir / "playlemma.db"
        self.policy_paths = {key: os.environ.get(POLICIES[key].env) for key in self.games}
        with closing(self.connect()) as db:
            db.executescript(SCHEMA)
            self.pinned_games = {key for key in self.games if db.execute(
                f"SELECT 1 FROM {POLICIES[key].table} LIMIT 1").fetchone()}
        self.banks = {}
        if self.mode != "engine":
            for key, game in self.games.items():
                public = game.lessons()
                self.banks[key] = {q["id"]: q for q in public}
                if not public or len(public) != len(self.banks[key]):
                    raise ValueError(f"{key} 题库为空或编号重复")

    def connect(self):
        conn = sqlite3.connect(self.db, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def component(self, key):
        return self.release.get("components", {}).get(key, "local")

    @staticmethod
    def lookup(db, owner, key, mid):
        if not isinstance(mid, str):
            raise Problem("缺少对局编号")
        row = db.execute("SELECT matches.*,rounds.context,p.version AS policy_version,"
                         "p.model AS policy_model FROM matches LEFT JOIN rounds USING(id) "
                         f"LEFT JOIN {POLICIES[key].table} AS p USING(id) "
                         "WHERE owner=? AND game=? AND matches.id=?", (owner, key, mid)).fetchone()
        if not row:
            raise Problem("找不到这局牌", 404)
        return row

    def catalog(self):
        games = []
        for key, game in self.games.items():
            info = dict(game.info(), component=self.component(key),
                        lesson_count=len(self.banks.get(key, {})))
            path = self.policy_paths[key]
            if self.mode != "academy" and (path or key in self.pinned_games):
                # The same profile label is also used for historical tables.
                info["profile_names"]["standard"] = "标准陪练"
                info["description"] += f"标准陪练开桌时固定版本。复盘沿用 {POLICIES[key].analysis}，练习按原题库判分。"
                try:
                    pin = champion(game, path=path)
                except Problem:
                    info.update(policy_status="unavailable", policy_version=None)
                else:
                    info.update(policy_status="champion" if pin else "baseline",
                                policy_version=pin["version"] if pin else None)
            games.append(info)
        return dict(mode=self.mode, release=self.release.get("release", "local"), games=games)

    def smoke(self):
        # Check the real database first. In-memory practice alone would mask a
        # missing or incompatible table in an upgraded installation.
        with closing(self.connect()) as db:
            for table, fields in (("matches", "id,owner,game,rules,seed,seat,profile,trace,result,component,updated"),
                                  ("rounds", "id,previous,context"),
                                  *((c.table, "id,version,model") for c in POLICIES.values()),
                                  ("attempts", "owner,game,lesson,objective,choice,reason,feedback,component,updated")):
                try:
                    db.execute(f"SELECT {fields} FROM {table} LIMIT 0")
                except sqlite3.Error as exc:
                    raise Problem(f"数据表 {table} 无法读取，请检查数据库版本", 503) from exc
        checks = {}
        for key, game in self.games.items():
            # The same referee, replay and grading paths as the UI, with no
            # writes to the student's database and no reserved user identity.
            with LOCKS[key], closing(sqlite3.connect(":memory:")) as db:
                db.row_factory = sqlite3.Row
                db.executescript(SCHEMA)
                item = {}
                if self.mode != "academy":
                    state = game.new_game(873000001)
                    profiles = game.info()["profiles"]
                    if key == "doudizhu":
                        # Bidding alone would leave the card-playing model untested.
                        item["bid"] = checked_choice(game, state, profiles[0])
                        state = game.play(state, len(game.actions(state)) - 1)
                    moves = {p: checked_choice(game, state, p) for p in profiles}
                    for candidate in set(moves.values()):
                        game.play(state, candidate)
                    method, count = self.check_replay(db, key, game)
                    item.update(profile=profiles[0], profiles=profiles, method=method, decisions=count)
                if self.mode != "engine":
                    # PP45 question 1 has multiple optimal actions under net.
                    q = list(self.banks[key].values())[1 if key == "pp45" else 0]
                    args = dict(game=key, lesson=q["id"], index=0, reason="自检")
                    feedback = self.practice(db, "probe", game, "grade", args)
                    if type(feedback["correct"]) is not bool or not feedback["explanation"]:
                        raise ValueError("无效的判分结果")
                    if key == "pp45":
                        best = feedback["best_indices"]
                        if len(best) < 2 or not all(game.grade(q["id"], i, "net")["correct"] for i in best):
                            raise ValueError("并列答案判分错误")
                    progress = self.practice(db, "probe", game, "lessons", args)["progress"][q["id"]]
                    if progress["attempts"] != 1 or progress["correct"] != feedback["correct"]:
                        raise ValueError("练习进度读回失败")
                    item["lessons"] = len(self.banks[key])
                checks[key] = dict(ok=True, **item)
        return dict(ok=True, games=checks)

    def check_replay(self, db, key, game):
        match = self.start(db, "probe", game, {}, seed=873000001)
        first = match
        while not match["result"]:
            row = self.lookup(db, "probe", key, match["id"])
            args = dict(revision=match["revision"])
            move = self.match(db, game, row, "choose", args)["choice"]
            if key == "doudizhu" and not match["view"]["public_cards"]:
                move = len(match["actions"]) - 1  # ensure a card-playing round
            match = self.match(db, game, row, "play", dict(args, index=move))
        if not match["decisions"] or sum(match["result"]["scores"]) != 0:
            raise ValueError("自检对局未正常结算")
        row = self.lookup(db, "probe", key, match["id"])
        review = self.match(db, game, row, "review", dict(step=first["revision"]))
        report = review["report"]
        index(report["choice"], len(first["actions"]))
        if (review["position"] != first or
                review["selected"] not in {action["index"] for action in report["actions"]}):
            raise ValueError("自检复盘与实际对局不一致")
        return report["method"], len(match["decisions"])

    def request(self, owner, route, data):
        key = data.get("game")
        if not isinstance(key, str) or key not in self.games:
            raise Problem("该游戏未启用", 404)
        training = route in ("lessons", "grade")
        if self.mode == ("engine" if training else "academy"):
            raise Problem("当前服务未启用此功能", 404)
        game = self.games[key]
        # Native PP45 engines use shared global weights. Serialize across profiles.
        with LOCKS[key], closing(self.connect()) as db, db:
            if training:
                return self.practice(db, owner, game, route, data)
            if route == "history":
                rows = db.execute(
                    "SELECT matches.id,seat,profile,result,updated,component,p.version AS policy_version "
                    f"FROM matches LEFT JOIN {POLICIES[key].table} AS p USING(id) "
                    "WHERE owner=? AND game=? ORDER BY updated DESC LIMIT 100", (owner, key))
                matches = []
                for row in rows:
                    item = dict(row, result=json.loads(row["result"]))
                    if item["policy_version"] is None:
                        del item["policy_version"]
                    matches.append(item)
                return dict(matches=matches)
            if route == "start":
                return self.start(db, owner, game, data)
            row = self.lookup(db, owner, key, data.get("id"))
            return self.match(db, game, row, route, data)

    def start(self, db, owner, game, data, *, seed=None):
        info = game.info()
        profile = option(data.get("profile", info["profiles"][0]), info["profiles"])
        if seed is None:
            seed = secrets.randbits(62)
        seat = index(data.get("seat", 0), info["seats"])
        previous = data.get("previous")
        pin = None
        if previous is not None:
            prior = self.lookup(db, owner, info["id"], previous)
            if not hasattr(game, "next_context") or json.loads(prior["result"]) is None:
                raise Problem("无法从这局继续下一副")
            # Retrying the same transition must not redeal or change partners.
            existing = db.execute("SELECT id FROM rounds WHERE previous=?", (previous,)).fetchone()
            if existing:
                row = self.lookup(db, owner, info["id"], existing["id"])
                return self.match(db, game, row, "state", {})
            context = game.next_context(replay(game, prior, json.loads(prior["trace"])))
            if context is None:
                raise Problem("本场已经结束，请开始新对局")
            seat, profile = prior["seat"], prior["profile"]
            pin = champion(game, row=prior)
            state = game.continue_game(seed, context)
        else:
            if profile == "standard":
                pin = champion(game, path=self.policy_paths[info["id"]])
            state = game.new_game(seed)
        trace = []
        state = advance(game, state, trace, seat, profile, pin=pin)
        row = dict(id=secrets.token_hex(16), game=info["id"], seat=seat, profile=profile,
                   component=self.component(info["id"]), policy_version=pin["version"] if pin else None)
        response = snapshot(game, row, state, trace)
        db.execute("INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (row["id"], owner, row["game"], info["rules"], row["component"], seed, seat,
                    profile, encode(trace), encode(response["result"]), time.time_ns()))
        if pin is not None:
            db.execute(f"INSERT INTO {POLICIES[row['game']].table} VALUES (?,?,?)",
                       (row["id"], pin["version"], encode(pin["model"])))
        if previous is not None:
            db.execute("INSERT INTO rounds VALUES (?,?,?)", (row["id"], previous, encode(context)))
        return response

    def match(self, db, game, row, route, data):
        trace = json.loads(row["trace"])
        selected = data.get("index")
        rev = data.get("revision")
        if route == "review":
            step = index(data.get("step"), len(trace))
            seat, selected, _ = trace[step]
            if seat != row["seat"]:
                raise Problem("只能复盘自己当时可见的局面", 403)
            trace = trace[:step]
        elif route != "state" and (type(rev) is not int or rev != len(trace)):
            # A lost response can be retried safely. Never replay a stale turn.
            if (route == "play" and type(rev) is int and type(selected) is int
                    and 0 <= rev < len(trace) and trace[rev][:2] == [row["seat"], selected]
                    and all(t[0] != row["seat"] for t in trace[rev + 1:])):
                route = "state"
            else:
                raise Problem("牌局已更新，请刷新后再试", 409)
        state = replay(game, row, trace)
        if route == "state":
            return snapshot(game, row, state, trace)
        if game.turn(state) != row["seat"]:
            raise Problem("当前无法操作这局牌", 409)
        if route == "play":
            action = index(selected, len(game.actions(state)))
            state = advance(game, state, trace, row["seat"], row["profile"], action,
                            pin=champion(game, row=row))
            response = snapshot(game, row, state, trace)
            cursor = db.execute("UPDATE matches SET trace=?,result=?,updated=? WHERE id=? AND trace=?",
                                (encode(trace), encode(response["result"]), time.time_ns(),
                                 row["id"], row["trace"]))
            if not cursor.rowcount:
                raise Problem("牌局已更新，请刷新后再试", 409)
            return response
        if route == "choose":
            pin = champion(game, row=row)
            result = dict(choice=checked_choice(game, state, row["profile"], pin),
                          revision=rev, profile=row["profile"])
            if pin is not None:
                result["policy_version"] = pin["version"]
            return result
        if route not in ("review", "analyze"):
            raise Problem("未知功能", 404)
        if selected is not None:
            index(selected, len(game.actions(state)))
        goals = game.info()["objectives"]
        objective = option(data.get("objective", goals[0]), goals)
        report = game.analyze(state, objective, include=selected)
        if row["policy_version"] is not None:
            analysis = POLICIES[row["game"]].analysis
            report["note"] = f"分析使用 {analysis}，建议可能与本桌陪练的选择不同。" + report["note"]
        return dict(position=snapshot(game, row, state, trace), report=report,
                    objective=objective, selected=selected, analyzed_by=self.component(row["game"]))

    def practice(self, db, owner, game, route, data):
        key = data["game"]
        bank = self.banks[key]
        goals = game.info().get("lesson_objectives", ["default"])
        goal = option(data.get("objective", goals[0]), goals)
        if route == "lessons":
            rows = db.execute("SELECT lesson,choice,reason,feedback,updated FROM attempts "
                              "WHERE owner=? AND game=? AND objective=? ORDER BY updated",
                              (owner, key, goal))
            progress = {}
            for row in rows:
                qid = row["lesson"]
                prev = progress.get(qid, {})
                progress[qid] = dict(attempts=prev.get("attempts", 0) + 1, choice=row["choice"],
                                     correct=json.loads(row["feedback"])["correct"],
                                     reason=row["reason"], updated=row["updated"] // 1000000)
            return dict(lessons=list(bank.values()), progress=progress, objective=goal)
        qid = data.get("lesson")
        if not isinstance(qid, str) or qid not in bank:
            raise Problem("找不到该题", 404)
        i = index(data.get("index"), len(bank[qid]["options"]))
        reason = data.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 500:
            raise Problem("理由最多 500 字")
        feedback = (game.grade(qid, i, goal) if "lesson_objectives" in game.info()
                    else game.grade(qid, i))
        db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?)",
                   (owner, key, qid, goal, i, reason.strip(), encode(feedback), time.time_ns(),
                    self.component(key)))
        return feedback
