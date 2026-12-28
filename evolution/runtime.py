"""Single-host PP45 release journal and research inbox. Only a trusted verifier calls stage."""
from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
from time import perf_counter, time as _now

from pp45.engine import deal
from pp45.player import View

from . import RULES, absolute
from .store import digest, encoded


DAY = 86400
PERCENTAGES = (5, 25, 100)
SHA = re.compile("[0-9a-f]{64}")
SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS releases(
  id INTEGER PRIMARY KEY, champion TEXT, canary TEXT, percent INTEGER,
  restore INTEGER, report_id TEXT, limits TEXT, since REAL, reason TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS reports ON releases(report_id) WHERE reason='stage';
INSERT OR IGNORE INTO releases(id,champion,percent,since,reason) VALUES(1,'deep',0,0,'initial');
CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, limits TEXT);
CREATE TABLE IF NOT EXISTS blocked(version TEXT PRIMARY KEY, incident TEXT);
CREATE TABLE IF NOT EXISTS pins(
  id TEXT PRIMARY KEY, version TEXT, experimental INTEGER, release INTEGER, peak_ms REAL);
CREATE TABLE IF NOT EXISTS events(
  seq INTEGER PRIMARY KEY, id TEXT UNIQUE, payload TEXT, sample TEXT UNIQUE,
  release INTEGER, peak_ms REAL, fault TEXT,
  version TEXT AS (json_extract(payload,'$.version')) STORED,
  speed TEXT AS (json_extract(payload,'$.speed')) STORED,
  opponent TEXT AS (json_extract(payload,'$.opponent')) STORED,
  status TEXT AS (json_extract(payload,'$.status')) STORED,
  research INTEGER AS (json_extract(payload,'$.research')) STORED);
CREATE INDEX IF NOT EXISTS by_phase ON events(release,version,speed,seq);
CREATE INDEX IF NOT EXISTS by_pair ON events(version,speed,opponent,seq) WHERE sample IS NOT NULL;
CREATE TABLE IF NOT EXISTS signals(
  id TEXT PRIMARY KEY, scope TEXT, cutoff INTEGER, payload TEXT, acked REAL);
CREATE INDEX IF NOT EXISTS by_scope ON signals(scope,cutoff);
CREATE TABLE IF NOT EXISTS withdrawals(id TEXT PRIMARY KEY, research INTEGER NOT NULL);
PRAGMA user_version=2;
COMMIT;
"""


@contextmanager
def _transaction(home, *, write=True, mirror=True):
    home = Path(home)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = home / "runtime.sqlite3"
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA user_version").fetchone()[0] < 2:
            db.executescript(SCHEMA)
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        watch = write and mirror and os.environ.get("PLAYLEMMA_PP_CHAMPION")
        before = _current(db)["champion"] if watch else None
        yield db
        changed = watch and before != _current(db)["champion"]
    if changed:
        from .pp_publish import publish
        publish(home)


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def _version(value):
    if _text(value) not in ("deep", "specialist") and not SHA.fullmatch(value):
        raise ValueError("invalid policy version")
    return value


def _number(x):
    return type(x) in (float, int) and 0 <= x < math.inf


def configure(home, *, max_ms, max_error_rate, window, seconds=DAY, games=200):
    """Operator-only measured service limits, frozen on the next successful stage."""
    if (not _number(max_ms) or not max_ms or not _number(max_error_rate) or max_error_rate >= 1
            or not _number(seconds) or type(games) is not int or games < 1
            or type(window) is not int or window < 1):
        raise ValueError("invalid rollout limits")
    limits = dict(max_ms=max_ms, max_error_rate=max_error_rate, window=window,
                  seconds=seconds, games=games)
    with _transaction(home) as db:
        db.execute("INSERT OR REPLACE INTO settings VALUES(1,?)", (json.dumps(limits),))


def _current(db):
    return db.execute("SELECT * FROM releases ORDER BY id DESC LIMIT 1").fetchone()


def _change(db, row, reason, **updates):
    values = dict(row, **updates, since=_now(), reason=reason)
    db.execute("""INSERT INTO releases(champion,canary,percent,restore,report_id,limits,since,reason)
                  VALUES(:champion,:canary,:percent,:restore,:report_id,:limits,:since,:reason)""",
               values)


def _restore(db, row, reason):
    if row["restore"] is not None:
        old = db.execute("SELECT * FROM releases WHERE id=?", (row["restore"],)).fetchone()
        _change(db, old, reason)


def _withdraw(db, version, reason):
    # An in-flight game can report a real defect after the split changed.
    row = _current(db)
    if row["canary"] and version == row["champion"]:
        _restore(db, row, reason)
        row = _current(db)
    if version == (row["canary"] or row["champion"]):
        _restore(db, row, reason)


def _blocked(db, version):
    return db.execute("SELECT 1 FROM blocked WHERE version=?", (version,)).fetchone() is not None


def policy_blocked(home, version):
    """Read only the quarantine flag, without scanning league history."""
    with _transaction(home, write=False) as db:
        return _blocked(db, version)


def _allowed(db, version):
    if _blocked(db, version):
        raise ValueError("policy quarantined")


def load_policy(home, version):
    """Load an exact artifact, including after a restart. Never resolve a moving alias."""
    from evolution.policies import player

    choose = player(Path(home), _version(version))
    if not callable(choose):
        raise ValueError("policy is not callable")

    def guarded(view):
        # A confirmed leak must also stop previously cached instances.
        with _transaction(home, write=False) as db:
            _allowed(db, version)
        action = choose(view)
        if type(action) is not int or not 0 <= action < len(view.actions):
            with _transaction(home) as db:
                _withdraw(db, version, "invalid")
            raise ValueError("illegal platform action")
        return action

    return guarded


def _used(db, report_id):
    # Include older phased releases. Restoring an earlier champion never unspends a report.
    return db.execute("SELECT 1 FROM releases WHERE report_id=? AND reason IN ('stage','promote')",
                      (report_id,)).fetchone() is not None


def released(home, report_id):
    with _transaction(home, write=False) as db:
        return _used(db, report_id)


def _eligible(db, expected, report_id):
    row = _current(db)
    if row["champion"] != expected or row["canary"] is not None:
        raise ValueError("champion changed or rollout already active")
    if _used(db, report_id):
        raise ValueError("report already used")
    return row


def stage(home, *, candidate, expected, report_id, passed, direct=False, expected_release=None):
    """Internal verifier boundary. Verify approval and the artifact before changing traffic."""
    if (passed is not True or type(direct) is not bool
            or (direct and type(expected_release) is not int)
            or not SHA.fullmatch(_text(report_id))
            or _version(candidate) == _version(expected)):
        raise ValueError("invalid release approval")
    with _transaction(home, write=False) as db:
        before = _eligible(db, expected, report_id)
        if direct and before["id"] != expected_release:
            raise ValueError("release changed during verification")
        _allowed(db, candidate)

    # Public 8JJ example in docs/evolution/replay.md reaches the late-game policy.
    state = deal(962000017)
    for i in (76, 0, 0, 9, 0, 0, 1, 1, 0, 0, 0):
        state = state.play(state.actions()[i])
    view = View.from_state(state)
    action = load_policy(home, candidate)(view)
    if type(action) is not int or not 0 <= action < len(view.actions):
        raise ValueError("illegal shadow action")

    with _transaction(home) as db:
        row = _eligible(db, expected, report_id)
        if row["id"] != before["id"]:
            raise ValueError("release changed during shadow check")
        # Recheck both content addresses after inference, including the fallback.
        for version in (candidate, expected):
            _allowed(db, version)
            load_policy(home, version)
        config = db.execute("SELECT limits FROM settings WHERE id=1").fetchone()
        fields = dict(restore=row["id"], report_id=report_id, limits=config[0] if config else None)
        if direct:
            if (Path(home) / "STOP").exists():
                raise InterruptedError("promotion paused")
            _change(db, row, "promote", champion=candidate, canary=None, percent=0, **fields)
        else:
            _change(db, row, "stage", canary=candidate, percent=PERCENTAGES[0], **fields)


def rollback(home):
    """Cancel the canary, or restore the predecessor of the current champion."""
    with _transaction(home) as db:
        row = _current(db)
        if row["restore"] is not None:
            old = db.execute("SELECT champion FROM releases WHERE id=?", (row["restore"],)).fetchone()
            _allowed(db, old[0])
            load_policy(home, old[0])
            _restore(db, row, "manual")


def match_policy(home, match_id, experimental):
    """Assign at most once per match. Only opted-in matches enter the random split."""
    _text(match_id)
    if type(experimental) is not bool:
        raise ValueError("experimental must be a boolean")
    with _transaction(home) as db:
        pin = db.execute("SELECT * FROM pins WHERE id=?", (match_id,)).fetchone()
        if pin:
            version = pin["version"]
            row = db.execute("SELECT * FROM releases WHERE id=?", (pin["release"],)).fetchone()
            _allowed(db, version)
            choose = load_policy(home, version)
        else:
            if db.execute("SELECT 1 FROM events WHERE id=?", (match_id,)).fetchone():
                raise ValueError("cannot assign an imported outcome")
            row = _current(db)
            trial = experimental and row["canary"] and secrets.randbelow(100) < row["percent"]
            version = row["canary"] if trial else row["champion"]
            try:
                _allowed(db, version)
                choose = load_policy(home, version)
            except (OSError, ValueError, RuntimeError):
                if row["restore"] is None:
                    raise
                _withdraw(db, version, "load_failed")
                row = _current(db)
                version = row["champion"]
                _allowed(db, version)
                choose = load_policy(home, version)
            db.execute("INSERT INTO pins VALUES(?,?,?,?,NULL)",
                       (match_id, version, experimental, row["id"]))

    def measured(view):
        start = perf_counter()
        action = choose(view)
        elapsed = (perf_counter() - start) * 1000
        if row["limits"]:
            with _transaction(home) as db:
                db.execute("UPDATE pins SET peak_ms=max(coalesce(peak_ms,0),?) WHERE id=?",
                           (elapsed, match_id))
        return action

    return version, measured


def _replay(e, event):
    seed, moves, seat = (event.get(k) for k in ("seed", "moves", "seat"))
    if (type(seed) is not int or type(seat) is not int or seat not in (0, 1)
            or not isinstance(moves, list)):
        raise ValueError("incomplete PP45 replay")
    state = deal(seed)
    key = digest(sorted(state.hands))
    for i in moves:
        if state.winner is not None or type(i) is not int or not 0 <= i < len(state.actions()):
            raise ValueError("invalid PP45 action")
        state = state.play(state.actions()[i])
    if (state.winner is None or (state.winner == seat) != e["win"]
            or state.scores[seat] != e["net"]):
        raise ValueError("inconsistent PP45 settlement")
    e.update(seed=seed, seat=seat, moves=moves)
    return key


def _observation(event):
    # Explicit allowlist: unlicensed moves, seeds and unknown fields never reach SQLite.
    e = dict(id=_text(event.get("id")), version=_version(event.get("version")),
             status=_text(event.get("status")), opponent=_text(event.get("opponent")),
             rules=event.get("rules", RULES), speed=_text(event.get("speed", "standard")),
             research=event.get("research"), training=event.get("training", False),
             experimental=event.get("experimental"), practice=event.get("practice", False),
             win=event.get("win"), net=event.get("net"))
    if e["rules"] != RULES or any(type(e[k]) is not bool for k in
                                  ("research", "training", "experimental", "practice")):
        raise ValueError("wrong rules or invalid permissions")
    e["research"] &= not e["practice"]
    e["training"] &= e["research"]
    if event.get("latency_ms") is not None:
        if not _number(event["latency_ms"]):
            raise ValueError("invalid latency")
        e["latency_ms"] = event["latency_ms"]
    if e["status"] != "complete":
        if e["win"] is not None or e["net"] is not None:
            raise ValueError("discipline and faults are not natural results")
        return e, None
    if (type(e["win"]) is not bool or type(e["net"]) not in (float, int)
            or not -60 <= e["net"] <= 60):
        raise ValueError("invalid PP45 result")
    if not e["research"]:
        return e, None
    if any(k in event for k in ("moves", "seed", "seat")):
        return e, _replay(e, event)
    return e, "match:" + e["id"]


def _fault(e):
    status = e["status"]
    if status == "complete":
        return None
    # Arena marks client discipline with these names, and platform faults separately.
    if e["opponent"].startswith("remote-") and status in ("invalid", "timeout", "forfeit"):
        return "external"
    if status in ("invalid", "illegal", "platform_invalid"):
        return "invalid"
    if status in ("leak", "leakage", "platform_leak"):
        return "leak"
    if status in ("timeout", "crash", "platform_error", "platform_timeout"):
        return "service"
    return "other"


def _cohorts(db, row):
    # Compare experimental control traffic, formal games and canary separately.
    # Service health covers every game. Strength summaries require permission.
    return [dict(r) for r in db.execute("""
        SELECT version,speed,json_extract(payload,'$.experimental') AS experimental,
            count(*) FILTER (WHERE status='complete' OR fault='service') AS total,
            count(*) FILTER (WHERE status='complete') AS completed,
            count(*) FILTER (WHERE fault='service') AS errors, max(peak_ms) AS max_ms,
            count(*) FILTER (WHERE sample IS NOT NULL AND peak_ms IS NOT NULL) AS measured,
            count(sample) AS samples,
            avg(json_extract(payload,'$.win')) FILTER (WHERE sample IS NOT NULL) AS win_rate,
            avg(json_extract(payload,'$.net')) FILTER (WHERE sample IS NOT NULL) AS mean_net
        FROM events WHERE release=? GROUP BY version,speed,experimental
        ORDER BY version,speed,experimental""", (row["id"],))]


def _monitor(home, db, row, e, fault):
    version = e["version"]
    if version != (row["canary"] or row["champion"]):
        return
    if fault not in (None, "service") or row["restore"] is None:
        return
    limits = json.loads(row["limits"]) if row["limits"] else None
    if not limits and not fault:
        return
    width = limits["window"] if limits else 1

    def recent(speed):
        return db.execute("""SELECT fault,peak_ms FROM events
            WHERE release=? AND version=? AND speed=? AND (status='complete' OR fault='service')
            ORDER BY seq DESC LIMIT ?""", (row["id"], version, speed, 2 * width)).fetchall()

    def violated(rows):
        errors = sum(r["fault"] == "service" for r in rows)
        if not limits:
            return bool(errors)
        return errors > limits["max_error_rate"] * width or any(
            r["peak_ms"] is not None and r["peak_ms"] > limits["max_ms"] for r in rows)

    # Disjoint service windows for a given version and time control.
    total = db.execute("""SELECT count(*) FROM events WHERE release=? AND version=? AND speed=?
            AND (status='complete' OR fault='service')""", (row["id"], version, e["speed"])).fetchone()[0]
    if total % width:
        return
    windows = recent(e["speed"])
    if violated(windows[:width]):
        if len(windows) == 2 * width and violated(windows[width:]):
            _restore(db, row, "service")
        return
    if (not row["canary"] or not limits or fault
            or _now() - row["since"] < limits["seconds"]):
        return
    # One release pointer: a healthy busy speed must not hide another speed.
    for group in _cohorts(db, row):
        if group["version"] != version or not group["total"]:
            continue
        last = recent(group["speed"])[:width]
        if (group["measured"] < limits["games"] or len(last) < width or violated(last)
                or any(r["peak_ms"] is None and r["fault"] is None for r in last)):
            return
    try:
        _allowed(db, version)
        load_policy(home, version)
    except (OSError, ValueError, RuntimeError):
        _restore(db, row, "load_failed")
        return
    i = PERCENTAGES.index(row["percent"])
    if i + 1 < len(PERCENTAGES):
        _change(db, row, "expand", percent=PERCENTAGES[i + 1])
    else:
        _change(db, row, "promote", champion=version, canary=None, percent=0)


def _redact(e, research):
    e["training"] = False
    if not research:
        e["research"] = False
        for k in ("seed", "moves", "seat"):
            e.pop(k, None)


def restrict(home, ids, research):
    """Enforce opt-out even when it races a queued or repeated delivery."""
    with _transaction(home) as db:
        for mid in ids:
            db.execute("""INSERT INTO withdrawals VALUES(?,?) ON CONFLICT(id)
                          DO UPDATE SET research=min(research,excluded.research)""", (mid,research))
            old = db.execute("SELECT seq,payload,sample FROM events WHERE id=?", (mid,)).fetchone()
            if old:
                e = json.loads(old["payload"])
                _redact(e, research)
                db.execute("UPDATE events SET payload=?,sample=? WHERE id=?",
                           (encoded(e).decode(), old["sample"] if research else None, mid))
                if old["sample"] and not research:
                    # Withdrawal can realign every absolute block after this sample.
                    # Keep the id for a late ack, without charging a cutoff or cooldown.
                    scope = digest(["rematch", e["version"], e["speed"], e["opponent"]])
                    db.execute("""UPDATE signals SET scope=NULL,acked=?,payload=NULL
                        WHERE scope=? AND acked IS NULL
                          AND ? BETWEEN json_extract(payload,'$.first_seq') AND cutoff""",
                               (_now(), scope, old["seq"]))


def observe(home, event):
    """Accept one referee outcome per id. Unbound imports can never promote a model."""
    e, sample = _observation(event)
    with _transaction(home) as db:
        rule = db.execute("SELECT research FROM withdrawals WHERE id=?", (e["id"],)).fetchone()
        if rule:
            _redact(e, rule[0])
            if not rule[0]:
                sample = None
        payload = encoded(e).decode()
        old = db.execute("SELECT payload FROM events WHERE id=?", (e["id"],)).fetchone()
        if old:
            if old[0] != payload:
                raise ValueError("conflicting result for match")
            return
        pin = db.execute("SELECT * FROM pins WHERE id=?", (e["id"],)).fetchone()
        if pin and (pin["version"] != e["version"] or pin["experimental"] != e["experimental"]):
            raise ValueError("match assignment mismatch")
        if sample and db.execute("SELECT 1 FROM events WHERE sample=?", (sample,)).fetchone():
            sample = None  # A replay or seat swap is not another independent deal.
        release = pin["release"] if pin and not e["practice"] else None
        latency = e.get("latency_ms")
        if pin and pin["peak_ms"] is not None:
            latency = max(latency or 0, pin["peak_ms"])
        fault = _fault(e)
        db.execute("""INSERT INTO events(id,payload,sample,release,peak_ms,fault)
                      VALUES(?,?,?,?,?,?)""", (e["id"], payload, sample, release, latency, fault))
        row = _current(db)
        if pin and fault == "leak":
            db.execute("INSERT OR IGNORE INTO blocked VALUES(?,?)", (e["version"], e["id"]))
        if pin and fault in ("invalid", "leak"):
            _withdraw(db, e["version"], fault)
        elif release == row["id"]:
            _monitor(home, db, row, e, fault)


def status(home):
    with _transaction(home, write=False) as db:
        row = _current(db)
        # Keep the predecessor visible to the league even while a new canary is running.
        target = db.execute("SELECT * FROM releases WHERE id=?", (row["restore"],)).fetchone()
        previous = target
        if row["canary"]:
            previous = db.execute("SELECT champion FROM releases WHERE id=?", (target["restore"],)).fetchone()
        count, eligible = db.execute("SELECT count(*),count(sample) FROM events").fetchone()
        blocked = [v for v, in db.execute("SELECT version FROM blocked ORDER BY version")]
        cohorts = _cohorts(db, row)
        active = [g for g in cohorts if g["version"] == (row["canary"] or row["champion"])]
        progress = {k: sum(g[k] for g in active) for k in ("total", "completed", "measured")}
        return dict(champion=row["champion"], canary=row["canary"], blocked=blocked,
                    previous=previous["champion"] if previous else None, percent=row["percent"],
                    rollback_target=target["champion"] if target else None,
                    report_id=row["report_id"], since=row["since"], reason=row["reason"],
                    release=row["id"], limits=json.loads(row["limits"]) if row["limits"] else None,
                    progress=progress, cohorts=cohorts, events=count, eligible=eligible)


def examples(home, limit=100):
    """Only verified, consented, complete trajectories. Training permission stays separate."""
    if type(limit) is not int or limit < 0:
        raise ValueError("invalid example limit")
    with _transaction(home, write=False) as db:
        return [json.loads(r[0]) for r in db.execute("""
            SELECT payload FROM events WHERE sample IS NOT NULL AND research=1
              AND status='complete' AND json_type(payload,'$.moves')='array'
            ORDER BY seq DESC LIMIT ?""", (limit,))]


def _outcomes(db, pair, cutoff=0):
    return db.execute("""
        SELECT seq, json_extract(payload,'$.win'), json_extract(payload,'$.net')
        FROM events WHERE sample IS NOT NULL AND version=? AND speed=? AND opponent=?
          AND research=1 AND status='complete' AND seq>?
        ORDER BY seq""", (*pair, cutoff))


def _windows(db, pair, cutoff, window, excess):
    # Freeze the first complete block per exact matchup. Neither it nor a consumed
    # block may be one of the two concerned windows.
    ref = None
    previous = set()
    count = losses = score = 0
    for seq, win, net in _outcomes(db, pair):
        if ref is not None and seq <= cutoff:
            continue
        count += 1
        losses += 1 - win
        score += net
        if count != window:
            continue
        if ref is None:
            ref = losses, score
        else:
            concerns = set()
            if losses - ref[0] > excess * window:
                concerns.add("loss")
            if ref[1] - score > .10 * window:
                concerns.add("net")
            both = previous & concerns
            if both:
                return dict(reason="loss" if "loss" in both else "net", cutoff=seq,
                            window=window, reference_loss=ref[0] / window,
                            reference_net=ref[1] / window)
            previous = concerns
        count = losses = score = 0


def _problems(db, volume, window, excess):
    now = _now()

    def since(scope):
        row = db.execute("SELECT cutoff,acked FROM signals WHERE scope=? ORDER BY cutoff DESC LIMIT 1",
                         (scope,)).fetchone()
        if row is None:
            return 0
        return row["cutoff"] if now - row["acked"] >= DAY else None

    for v, speed, opponent, end in db.execute("""
            SELECT version,speed,opponent,max(seq) FROM events WHERE research AND fault IS NOT NULL
            GROUP BY version,speed,opponent ORDER BY max(seq)"""):
        scope = digest(["anomaly", v, speed, opponent])
        cutoff = since(scope)
        if cutoff is not None and end > cutoff:
            problem = db.execute("SELECT status FROM events WHERE seq=?", (end,)).fetchone()[0]
            yield scope, dict(reason="anomaly", version=v, speed=speed, opponent=opponent,
                              status=problem, cutoff=end)

    for v, speed, opponent, n in db.execute("""
            SELECT version,speed,opponent,count(*) FROM events WHERE sample IS NOT NULL
            GROUP BY version,speed,opponent HAVING count(*)>=? ORDER BY min(seq)""",
            (min(3 * window, absolute.WINDOW),)):
        pair = v, speed, opponent
        # Share the rematch watermark. An existing relative signal takes precedence.
        scope = digest(["rematch", *pair])
        cutoff = since(scope)
        if cutoff is None:
            continue
        evidence = _windows(db, pair, cutoff, window, excess) if n >= 3 * window else None
        if not evidence and n >= absolute.WINDOW:
            evidence = absolute.detect(_outcomes(db, pair, cutoff))
        if evidence:
            yield scope, dict(evidence, version=v, speed=speed, opponent=opponent)

    for v, speed in db.execute("""
            SELECT version,speed FROM events WHERE sample IS NOT NULL
            GROUP BY version,speed HAVING count(*)>=? ORDER BY min(seq)""", (volume,)):
        scope = digest(["volume", v, speed])
        cutoff = since(scope)
        if cutoff is not None:
            n, end = db.execute("""SELECT count(*),max(seq) FROM events WHERE sample IS NOT NULL
                   AND version=? AND speed=? AND seq>?""", (v, speed, cutoff)).fetchone()
            if n >= volume:
                yield scope, dict(reason="volume", version=v, speed=speed, count=n, cutoff=end)


def trigger(home, *, volume=2000, window=200, excess=0.05):
    """Return the same durable request until ack, even if more events arrive."""
    if (type(volume) is not int or volume < 1 or type(window) is not int or window < 1
            or not _number(excess) or excess > 1):
        raise ValueError("invalid trigger thresholds")
    with _transaction(home) as db:
        pending = db.execute("SELECT payload FROM signals WHERE acked IS NULL").fetchone()
        if pending:
            return json.loads(pending[0])
        for scope, request in _problems(db, volume, window, excess):
            identity = [scope, request["cutoff"]]
            if "scanned" in request:
                # Removing a whole block can leave the same cutoff but a new snapshot.
                identity.append(request["scanned"])
            key = request["id"] = digest(identity)
            db.execute("INSERT INTO signals VALUES(?,?,?,?,NULL)",
                       (key, scope, request["cutoff"], encoded(request).decode()))
            return request


def ack(home, trigger_id):
    """Acknowledge exactly that snapshot. Retries cannot extend its cooldown."""
    with _transaction(home) as db:
        cursor = db.execute("UPDATE signals SET acked=coalesce(acked,?) WHERE id=?",
                            (_now(), _text(trigger_id)))
        if not cursor.rowcount:
            raise ValueError("unknown trigger")
