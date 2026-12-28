"""Small single-host registry. Only the coordinator writes experiments."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sqlite3
from tempfile import NamedTemporaryFile

from pp45.engine import deal


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = encoded(value) + b"\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def seal(path, value):
    if path.exists():
        if encoded(read(path)) != encoded(value):
            raise ValueError(f"frozen input changed: {path.name}")
    else:
        save(path, value)


@contextmanager
def coordinator(home):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (home / "coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("this league already has an active coordinator") from None
        yield


@contextmanager
def registry(home):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(home / "league.sqlite3", timeout=10)
    try:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS draws (
          seed INTEGER PRIMARY KEY, hands TEXT UNIQUE NOT NULL, tag TEXT NOT NULL, idx INTEGER,
          UNIQUE(tag,idx));
        CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, lock TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, round INTEGER UNIQUE NOT NULL);
        """)
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def signature(seed):
    return digest(sorted(deal(seed).hands))


def reserve(home, tag, n, supplied=None, *, signature_for=signature):
    """An allocated block cannot be replaced even following an interrupted run."""
    if n <= 0 or (supplied is not None and len(supplied) != n):
        raise ValueError("invalid allocation")
    with registry(home) as db:
        old = [s for s, in db.execute("SELECT seed FROM draws WHERE tag=? ORDER BY idx", (tag,))]
        if old:
            if len(old) != n or (supplied is not None and old != supplied):
                raise ValueError("allocation mismatch")
            return old
        seeds = supplied if supplied is not None else [secrets.randbits(62) for _ in range(n)]
        if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
            raise ValueError("invalid seed")
        if (home / "history.sqlite3").exists():
            from .history import overlaps
            if overlaps(home, seeds):
                raise ValueError("historical deal overlap")
        try:
            db.executemany("INSERT INTO draws VALUES(?,?,?,?)",
                           ((s, signature_for(s), tag, i) for i, s in enumerate(seeds)))
        except sqlite3.IntegrityError:
            raise ValueError("duplicate seed or initial hands") from None
        return seeds


def spend(home, lock):
    with registry(home) as db:
        db.execute("INSERT OR IGNORE INTO attempts(lock) VALUES(?)", (lock,))
        return db.execute("SELECT id FROM attempts WHERE lock=?", (lock,)).fetchone()[0]


def assert_allocation(home, tag, seeds, *, signature_for=signature):
    with registry(home) as db:
        rows = db.execute("SELECT seed,hands FROM draws WHERE tag=? ORDER BY idx", (tag,)).fetchall()
    if rows != [(s, signature_for(s)) for s in seeds]:
        raise ValueError("deal ledger mismatch")
