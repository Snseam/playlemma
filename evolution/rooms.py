"""Private practice rooms. One transaction per turn, one binding per room."""
import json
import re
import secrets
import time

from pp45.player import View

from . import arena, room_cards as cards, room_rules as rules, store
from .arena import Problem, check, encode, row_game

# Keep room trajectories out of the v1 public board, outbox, and training inbox.
# A bounded 8/10-hand journal is written atomically with each action receipt.
ROOM_SCHEMA = """
CREATE TABLE IF NOT EXISTS room_proposals(
 id TEXT PRIMARY KEY, owner TEXT REFERENCES bots(id), created REAL, data TEXT);
CREATE INDEX IF NOT EXISTS proposal_owner ON room_proposals(owner,created);
CREATE TABLE IF NOT EXISTS room_offers(
 id TEXT PRIMARY KEY, owner TEXT REFERENCES bots(id), expires REAL, data TEXT);
CREATE INDEX IF NOT EXISTS offer_expiry ON room_offers(expires);
CREATE INDEX IF NOT EXISTS offer_owner ON room_offers(owner);
CREATE TABLE IF NOT EXISTS rooms(
 id TEXT PRIMARY KEY, owner TEXT REFERENCES bots(id), idem TEXT NOT NULL,
 offer TEXT UNIQUE NOT NULL, created REAL, units INTEGER, status TEXT, data TEXT,
 UNIQUE(owner,idem));
CREATE UNIQUE INDEX IF NOT EXISTS one_room ON rooms(owner) WHERE status IN ('pending','playing');
CREATE INDEX IF NOT EXISTS room_recent ON rooms(created);
CREATE INDEX IF NOT EXISTS room_owner_recent ON rooms(owner,created);
CREATE TABLE IF NOT EXISTS room_receipts(
 room TEXT REFERENCES rooms(id), turn TEXT, body TEXT, receipt TEXT,
 PRIMARY KEY(room,turn));
"""


def save(db, room):
    if room["status"] not in arena.ACTIVE:
        room.setdefault("ended", time.time())
    db.execute("UPDATE rooms SET status=?,data=? WHERE id=?",
               (room["status"], encode(room), room["id"]))


def check_time(bot, contract):
    prefs = json.loads(bot["settings"])
    now = time.time()
    duration = contract["units"] * 2 * contract["seat_seconds_per_hand"]
    check(arena.available(prefs, now) and bot["expires"] > now + duration,
          "报名时段不符或凭据不能覆盖整房", 409)


def available(home, version):
    from .runtime import policy_blocked
    check(not policy_blocked(home, version), "基础陪练暂停使用", 503,
          reason="PACKAGE_UNAVAILABLE")


def baseline(home, version):
    if version == cards.PP48.policy:
        from .room_policy import choose48
        available(home, version)
        return choose48
    check(version == cards.PP45.policy, "未知陪练版本", 409)
    from .runtime import load_policy
    return load_policy(home, version)


def signature48(seed):
    return store.digest([cards.PP48.rules, sorted(cards.deal(cards.PP48, seed, 0).hands)])


def allocation_options(contract):
    return {"signature_for": signature48} if contract["rules"] == cards.PP48.rules else {}


def new_hand(room, leader):
    number = len(room["games"]) + 1
    g = dict(hand_no=number, first=leader, rules=room["contract"]["rules"], seat=room["seat"],
             speed=room["speed"], status="playing", seed=room["seeds"][number - 1],
             steps=[], used=[0., 0.])
    arena.start_clock(g, leader)
    room["games"].append(g)


def play(room, state, index, duration):
    g = room["games"][-1]
    move = state.actions()[index]
    end = arena.play(g, state, index, duration)
    g["steps"][-1].update(seat=state.turn, move=arena.move_data(move))
    if end.winner is not None:
        leader = cards.next_leader(end.winner, g["hand_no"], room["contract"]["units"])
        if leader is None:
            room["status"] = "complete"
        else:
            # A losing hand with an effective bomb can have positive net.
            new_hand(room, leader)


def expire(room, restarting=False):
    if room["status"] == "pending" and time.time() >= room["contract"]["expires"]:
        room["status"] = "expired"
    if room["status"] == "playing":
        g = room["games"][-1]
        arena.expire(g)
        if g["status"] != "playing":
            room["status"] = "disputed" if restarting else g["status"]


def settlement(g):
    left, bombs = g["left"], g["bombs"]
    variant = cards.BY_RULES[g["rules"]]
    remaining, shutout, bonus = cards.score_parts(left, bombs, variant.size,
                                                  variant.scoring["effective_bomb_points"])
    check(remaining + shutout + bonus == g["scores"][0], "小局分项不一致", 409)
    return dict(hand_no=g["hand_no"], leader=g["first"], finisher=g["winner"],
                net=g["scores"], remaining=[remaining, -remaining], shutout=[shutout, -shutout],
                bomb_points=[bonus, -bonus], effective_bombs=bombs, left=left)


def totals(games):
    score = sum(g["scores"][0] for g in games if g["status"] == "complete")
    return [score, -score]


def context(room, g):
    previous = room["games"][:g["hand_no"] - 1]
    hands = room["contract"]["units"]
    return dict(hands=hands, future_hands=hands - g["hand_no"], leader=g["first"],
                previous_finisher=previous[-1]["winner"] if previous else None,
                scores_before=totals(previous), objective="room_net")


def summary(room):
    contract = room["contract"]
    games = room["games"]
    result = dict(protocol="arena-v2", room_id=room["id"], status=room["status"],
                  game=contract["request"]["game"], template=contract["request"]["template"],
                  cards_per_seat=contract["cards_per_seat"],
                  created=room["created"], expires=contract["expires"], speed=room["speed"],
                  version=contract["version"], client_version=contract["request"]["client_version"],
                  contract_hash=contract["contract_hash"], binding_id=contract["binding_id"],
                  track_id=contract["track_id"], hands=contract["units"], mode="practice",
                  hand_no=len(games), seq=sum(len(g["steps"]) for g in games),
                  settlements=[settlement(g) for g in games if g["status"] == "complete"])
    if games:
        result.update(seat=room["seat"], scores_so_far=totals(games))
    if room["status"] not in arena.ACTIVE:
        result.update(type="result", net=None, winner=None, scores=None, review=room.get("review"),
                      discipline=room["status"] if room["status"] in arena.PENALTIES else None)
        if room["status"] == "complete":
            scores = result["scores_so_far"]
            result.update(scores=scores, net=scores[room["seat"]],
                          winner=None if scores[0] == 0 else int(scores[1] > 0))
    return result


def turn_fields(room, g):
    hid = f"{room['id']}-{g['hand_no']}"
    return dict(hand_id=hid, turn_id=f"{hid}-t{len(g['steps'])}", revision=len(g["steps"]))


def current_hand(room):
    g = room["games"][-1]
    check(g["rules"] == room["contract"]["rules"] and g["seat"] == room["seat"]
          and g["hand_no"] == len(room["games"]) and g["speed"] == room["speed"]
          and g["seed"] == room["seeds"][g["hand_no"] - 1], "小局与房间不一致", 409)
    return g


def snapshot(room, after):
    result = summary(room)
    result["contract"] = room["contract"]
    if room["status"] == "playing":
        g = current_hand(room)
        s = arena.rebuild(g)
        check(s.turn == room["seat"], "平台正在出牌，请刷新", 409)
        codes = cards.draw(cards.BY_RULES[g["rules"]], g["seed"])[room["seat"]]
        result.update(arena.frame(s, room["seat"], codes))
        result.update(**turn_fields(room, g), type="turn", room=context(room, g),
                      legal_hash=arena.action_hash(s.actions()),
                      remaining_ms=max(0, int(1000 * (g["budget"] - (arena.elapsed(g) or 0)))))
    if after is not None:
        check(type(after) is int and 0 <= after <= result["seq"], "事件游标无效", 409)
        steps = ((g, step) for g in room["games"] for step in g["steps"])
        result["events"] = [dict(seq=i, hand_no=g["hand_no"], seat=step["seat"], **step["move"])
                            for i, (g, step) in enumerate(steps, 1) if i > after]
    return result


def verify_journal(home, room, frames=None):
    """Check the whole chain before recovery or replay, including the deal ledger."""
    contract = room["contract"]
    rules.validate(contract, room["owner"])
    games = room["games"]
    leader = room["first"]
    check(room["speed"] == rules.BUDGETS[contract["request"]["budget"]]
          and room["seat"] in (0, 1) and leader in (0, 1)
          and 0 < len(games) <= len(room["seeds"]) == contract["units"], "房间记录不一致", 409)
    try:
        store.assert_allocation(home, room["draw_tag"], room["seeds"], **allocation_options(contract))
    except ValueError as exc:
        raise Problem(409, "发牌登记不一致") from exc
    for number, g in enumerate(games, 1):
        check(g["seat"] == room["seat"] and g["first"] == leader and g["hand_no"] == number
              and g["rules"] == contract["rules"]
              and g["seed"] == room["seeds"][number - 1] and g["speed"] == room["speed"],
              "房间衔接不一致", 409)
        current = [] if frames is not None else None
        state = arena.rebuild(g, current)
        if state.winner is not None:
            check(g["status"] == "complete" and list(state.bombs) == g["bombs"]
                  and list(map(len, state.hands)) == g["left"], "终局信息不一致", 409)
        else:
            check(g is games[-1] and room["status"] != "complete" and state.turn == g["actor"]
                  and (room["status"] != "playing" or g["status"] == "playing"), "小局不完整", 409)
        leader = state.winner
        if frames is not None:
            for f in current:
                f.update(hand_no=number, room=context(room, g))
            frames.extend(current)
    check((leader is not None) == (room["status"] == "complete")
          and (leader is None or len(games) == contract["units"]), "整房结算不一致", 409)


def replay(home, room):
    check(room["games"] and room["status"] not in arena.ACTIVE, "尚无可回放的房间", 409)
    frames = []
    verify_journal(home, room, frames)
    return dict(result=summary(room), contract=room["contract"], frames=frames)


class Rooms:
    def __init__(self, parent):
        self.parent = parent

    @staticmethod
    def get(db, uid, rid):
        return row_game(db.execute("SELECT data FROM rooms WHERE owner=? AND id=?", (uid, rid)).fetchone())

    def sweep(self, db, restarting=False, invitations_only=False):
        now = time.time()
        db.execute("DELETE FROM room_offers WHERE expires<=?", (now,))
        for row in db.execute("SELECT data FROM rooms WHERE status IN ('pending','playing')").fetchall():
            room = row_game(row)
            if invitations_only and room["status"] != "pending":
                continue
            expire(room, restarting)
            if restarting and room["status"] == "playing":
                try:
                    verify_journal(self.parent.home, room)
                except (Problem, ValueError, OSError, KeyError, TypeError, IndexError):
                    room["status"] = "disputed"
            if room["status"] not in arena.ACTIVE:
                save(db, room)

    @staticmethod
    def settings(db, uid, revoke):
        db.execute("DELETE FROM room_offers WHERE owner=?", (uid,))
        for row in db.execute("SELECT data FROM rooms WHERE owner=? AND status IN ('pending','playing')",
                              (uid,)).fetchall():
            room = row_game(row)
            if room["status"] == "pending" or revoke:
                room["status"] = "cancelled" if room["status"] == "pending" else "forfeit"
                save(db, room)

    def preview(self, db, bot, data):
        spec = rules.normalize(data, bot["model"])
        variant = rules.variant_of(spec)
        available(self.parent.home, variant.policy)
        if spec["mode"] == "challenge":
            return dict(status="PRACTICE_ONLY", allowed_modes=["practice"],
                        issues=[dict(path="/opponent/selection", code="NO_VERIFIED_CHAMPION",
                                     message="该房规暂无通过验收的主力，请另选私密练习")],
                        alternative=dict(mode="practice", opponent=dict(selection="compatible_baseline")))
        uid = bot["id"]
        offer_id = secrets.token_hex(16)
        contract = rules.offer(spec, uid, offer_id, time.time() + arena.TTL)
        check_time(bot, contract)
        check(db.execute("SELECT count(*) FROM room_offers WHERE owner=?", (uid,)).fetchone()[0] < 32,
              "有效预览过多，请稍后重试", 429)
        db.execute("INSERT INTO room_offers VALUES(?,?,?,?)", (offer_id, uid, contract["expires"], encode(contract)))
        diff = [
            {"path": "/format/hands", "from": 1, "to": contract["units"]},
            {"path": "/format/next_leader", "from": "none", "to": spec["format"]["next_leader"]}]
        if variant == cards.PP48:
            diff.extend([{"path": "/cards_per_seat", "from": 15, "to": 16},
                         {"path": "/aaa_bomb", "from": False, "to": True},
                         {"path": "/last_four_two", "from": True, "to": False},
                         {"path": "/changes/shutout_extra", "from": 15, "to": 16}])
        return dict(**contract, status="READY", expires_in_s=arena.TTL, allowed_modes=["practice"],
                    issues=[], diff=diff)

    @staticmethod
    def propose(db, bot, data):
        terms = rules.proposal(data, bot["model"])
        uid = bot["id"]
        pid = store.digest(["proposal/1", uid, terms])
        old = db.execute("SELECT data FROM room_proposals WHERE owner=? AND id=?", (uid, pid)).fetchone()
        if old:
            return row_game(old)
        check(db.execute("SELECT count(*) FROM room_proposals WHERE owner=?", (uid,)).fetchone()[0] < 8,
              "每个参赛凭据最多登记 8 份提案", 429)
        item = dict(proposal_id=pid, status="submitted", created=time.time(), **terms)
        db.execute("INSERT INTO room_proposals VALUES(?,?,?,?)", (pid, uid, item["created"], encode(item)))
        return item

    def create(self, db, bot, data, key):
        uid = bot["id"]
        check(isinstance(key, str) and re.fullmatch(r"[\w-]{1,64}", key, re.ASCII), "请提供 Idempotency-Key")
        check(data.keys() == {"offer_id", "contract_hash", "client_version"}
              and all(isinstance(v, str) for v in data.values()), "确认单字段无效")
        old = db.execute("SELECT data FROM rooms WHERE owner=? AND idem=?", (uid, key)).fetchone()
        if old:
            existing = row_game(old)
            check(data == existing["creation"], "幂等键已用于不同房间", 409)
            return existing["receipt"]
        row = db.execute("SELECT data FROM room_offers WHERE id=? AND owner=?",
                         (data["offer_id"], uid)).fetchone()
        check(row, "确认单失效，请重新预览", 409, reason="STALE_OFFER")
        contract = row_game(row)
        check(data["contract_hash"] == contract["contract_hash"] and data["client_version"] == bot["model"],
              "版本或确认单不一致", 409, reason="STALE_OFFER")
        rules.validate(contract, uid)
        available(self.parent.home, contract["version"])
        check_time(bot, contract)
        now = time.time()
        check(now < contract["expires"], "确认单已过期", 409, reason="STALE_OFFER")
        self.parent.capacity(db, uid, now, json.loads(bot["settings"])["daily_limit"], contract["units"])
        rid = secrets.token_hex(16)
        receipt = dict(room_id=rid, contract_hash=contract["contract_hash"], status="pending")
        room = dict(id=rid, owner=uid, contract=contract, status="pending", created=now,
                    speed=rules.BUDGETS[contract["request"]["budget"]], games=[],
                    creation=data, receipt=receipt, draw_tag="room-private:" + secrets.token_hex(16))
        db.execute("INSERT INTO rooms VALUES(?,?,?,?,?,?,?,?)",
                   (rid, uid, key, data["offer_id"], now, contract["units"], "pending", encode(room)))
        db.execute("DELETE FROM room_offers WHERE id=?", (data["offer_id"],))
        return receipt

    def accept(self, db, bot, room, data):
        contract = room["contract"]
        check(data == {"contract_hash": contract["contract_hash"], "client_version": bot["model"]},
              "确认单或版本不匹配", 409, reason="STALE_OFFER")
        if "acceptance" in room:
            return room["acceptance"]
        check(room["status"] == "pending" and contract["expires"] > time.time(), "房间已失效", 409)
        rules.validate(contract, bot["id"])
        check_time(bot, contract)
        available(self.parent.home, contract["version"])
        # The random tag belongs to the pending room, not the HTTP request.
        # A crash after reservation must recover the identical deal stream.
        try:
            seeds = store.reserve(self.parent.home, room["draw_tag"], contract["units"],
                                  **allocation_options(contract))
            store.assert_allocation(self.parent.home, room["draw_tag"], seeds, **allocation_options(contract))
        except ValueError as exc:
            raise Problem(503, "暂时无法登记整房新牌") from exc
        receipt = dict(room_id=room["id"], status="playing", hand_no=1, binding_id=contract["binding_id"])
        room.update(status="playing", seeds=seeds, acceptance=receipt,
                    seat=secrets.randbelow(2), first=secrets.randbelow(2))
        new_hand(room, room["first"])
        save(db, room)
        return receipt

    @staticmethod
    def submit(db, room, data):
        check(set(data) == {"hand_id", "turn_id", "revision", "legal_hash", "index"}
              and isinstance(data["turn_id"], str) and type(data["revision"]) is int, "动作字段无效")
        key = room["id"], data["turn_id"]
        request_hash = store.digest(data)
        old = db.execute("SELECT body,receipt FROM room_receipts WHERE room=? AND turn=?", key).fetchone()
        if old:
            check(old["body"] == request_hash, "回合已提交不同动作", 409)
            return json.loads(old["receipt"])
        check(room["status"] == "playing", "房间没有进行中的小局", 409)
        rules.validate(room["contract"], room["owner"])
        g = current_hand(room)
        check(g["actor"] == room["seat"] and all(data[k] == v for k, v in turn_fields(room, g).items()),
              "不是本座的当前回合", 409)
        duration = arena.elapsed(g)
        state = arena.rebuild(g)
        check(data["legal_hash"] == arena.action_hash(state.actions()), "动作表已变化", 409)
        index = data["index"]
        if duration is None or duration >= g["budget"]:
            room["status"] = "disputed" if duration is None else "timeout"
        elif type(index) is not int or not 0 <= index < len(state.actions()):
            room["status"] = "invalid"
        else:
            play(room, state, index, duration)
        save(db, room)
        result = dict(room_id=room["id"], status=room["status"], turn_id=data["turn_id"],
                      accepted=len(g["steps"]) > data["revision"], seq=summary(room)["seq"])
        db.execute("INSERT INTO room_receipts VALUES(?,?,?,?)", (*key, request_hash, encode(result)))
        return result

    def advance(self, uid, rid):
        # If the platform finishes, it also leads the next hand. Stop only at
        # the next human turn. Persist each transition before starting another.
        with self.parent.locks[int(rid, 16) % len(self.parent.locks)]:
            while True:
                with self.parent.transaction() as db:
                    room = self.get(db, uid, rid)
                if room["status"] != "playing":
                    return
                g = current_hand(room)
                if g["actor"] == room["seat"]:
                    return
                before = store.digest(room)
                try:
                    rules.validate(room["contract"], uid)
                    state = arena.rebuild(g)
                    view = View.from_state(state)
                    choose = baseline(self.parent.home, room["contract"]["version"])
                    index = choose(view)
                    duration = arena.elapsed(g)
                    if duration is None:
                        room["status"] = "disputed"
                    elif duration >= g["budget"]:
                        room["status"] = "platform_error"
                    elif type(index) is not int or not 0 <= index < len(view.actions):
                        room["status"] = "platform_invalid"
                    else:
                        play(room, state, index, duration)
                except Problem:
                    room["status"] = "disputed"
                except Exception:
                    room["status"] = "platform_error"
                with self.parent.transaction() as db:
                    current = self.get(db, uid, rid)
                    if current["status"] != "playing" or store.digest(current) != before:
                        return
                    save(db, room)

    def request(self, method, path, token="", data=None, after=0, key=None):
        data = {} if data is None else data
        check(isinstance(data, dict))
        if method == "GET":
            if path == "games/pp45/rule-catalog":
                return dict(templates=[rules.catalog(v) for v in cards.VARIANTS])
            for variant in cards.VARIANTS:
                if path in (f"games/{variant.game}/templates", "templates/" + variant.template):
                    return rules.catalog(variant)
        if method == "POST" and path in ("register", "revoke"):
            return self.parent.request(method, path, token, data)
        with self.parent.transaction() as db:
            self.parent.sweep(db)
            bot = self.parent.authenticate(db, token)
            uid = bot["id"]
            if (method, path) == ("GET", "me"):
                rows = db.execute("SELECT data FROM rooms WHERE owner=? ORDER BY created DESC LIMIT 100", (uid,))
                proposals = db.execute("SELECT data FROM room_proposals WHERE owner=? ORDER BY created DESC", (uid,))
                return dict(version=bot["model"], settings=json.loads(bot["settings"]),
                            rooms=[summary(row_game(row)) for row in rows],
                            proposals=[row_game(row) for row in proposals])
            if (method, path) == ("POST", "proposals"):
                return self.propose(db, bot, data)
            if method == "GET" and re.fullmatch(r"proposals/[a-f0-9]{64}", path):
                return row_game(db.execute("SELECT data FROM room_proposals WHERE owner=? AND id=?",
                                           (uid, path.split("/")[1])).fetchone())
            if (method, path) == ("POST", "rooms/preview"):
                return self.preview(db, bot, data)
            if (method, path) == ("POST", "rooms"):
                return self.create(db, bot, data, key)
            route = re.fullmatch(r"rooms/([a-f0-9]{32})(?:/([a-z]+))?", path)
            check(route, "找不到接口", 404)
            rid, action = route.groups()
            room = self.get(db, uid, rid)
            if method == "POST" and action in ("decline", "forfeit", "review"):
                check(not data)
                if action == "review":
                    check(room["games"] and room["status"] not in arena.ACTIVE, "尚未结算", 409)
                    room["review"] = "requested"
                else:
                    before, end = ("pending", "declined") if action == "decline" else ("playing", "forfeit")
                    check(room["status"] in (before, end), "当前房间状态不允许该操作", 409)
                    room["status"] = end
                save(db, room)
                return summary(room)
            if method == "POST" and action == "accept":
                result = self.accept(db, bot, room, data)
            elif method == "POST" and action == "actions":
                result = self.submit(db, room, data)
            else:
                check(method == "GET" and action in (None, "events", "replay"), "找不到接口", 404)
        if action == "replay":
            # Immutable finished hands can be rebuilt without holding the writer lock.
            return replay(self.parent.home, room)
        self.advance(uid, rid)
        if method == "POST":
            return result
        with self.parent.transaction() as db:
            self.parent.authenticate(db, token)
            room = self.get(db, uid, rid)
            before = room["status"]
            expire(room)
            if room["status"] != before:
                save(db, room)
        if room["status"] == "playing":
            rules.validate(room["contract"], uid)
        return snapshot(room, after if action == "events" else None)
