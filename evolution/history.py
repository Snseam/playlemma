"""Bounded PP45 history snapshot. Only explicit preparation reads old experiments."""

import argparse
from collections import defaultdict
from contextlib import closing
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from pp45 import engine

from . import PP, ROOT, RULES


_LEAGUE = ROOT / "benchmarks" / "pp45_league"
_FORMAT = 1
_OMISSIONS = [
    "V12 local development uses the preflight ranges, without a complete raw dev replay inventory.",
    "No exhaustive scan of pre-V12 archives, side experiments, tests or unrecorded warmups.",
    "No pp45_kl, pp45_adapt, pp45_transfer or pp45_dynamic sweep.",
    "No synthetic hidden worlds, external games or new runs outside the listed sources.",
]


def _inventory():
    """Follow the round 2 and 13 preflights without importing any experiment runners."""
    groups = defaultdict(set)
    sources = set()

    def source(path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing PP45 historical source: {path}")
        sources.add(str(path.relative_to(ROOT)))
        return path

    def read(path):
        return json.loads(source(path).read_bytes())

    def records(path):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(source(path), "rb") as stream:
            for row in stream:
                yield json.loads(row)

    def window(group, start, n):
        if type(start) is not int or type(n) is not int or n <= 0:
            raise ValueError(f"Invalid historical window in {group}")
        groups[group].update(range(start, start + n))

    def check(count, expected, group):
        if count != expected:
            raise ValueError(f"Incomplete PP45 history for {group}: {count} vs {expected}")

    v12, v13, v14 = (PP / f"v{n}_data" for n in (12, 13, 14))
    for mode in ("formal-pure", "formal-strict", "formal-time", "paired-k48"):
        for match in read(v12 / mode / "protocol.json")["spec"]["matches"]:
            window("v12_formal", match["seed"], match["deals"])
    for _, _, start, n in read(v13 / "protocol.json")["tasks"]:
        window("v13_formal", start, n)
    fleet = read(v14 / "fleet/manifest.json")
    for batch in fleet["batches"].values():
        check(batch["end"] - batch["start"] + 1, batch["deals"], "v14_fleet")
        window("v14_fleet", batch["start"], batch["deals"])
    check(len(groups["v14_fleet"]), fleet["development_deals"] + fleet["training_games"], "v14_fleet")
    check(len(set.union(*groups.values())), read(_LEAGUE / "check.json")["previous_unique_seeds"],
          "formal + fleet")

    groups["v12_train"].update(row[0] for row in records(v12 / "olddev.gz"))
    for path in sorted(v12.glob("league/r*/records.jsonl")):
        groups["v12_train"].update(row[0] for row in records(path))
    for batch in read(v12 / "fit2/report.json")["data"]:
        window("v12_train", batch["start"], batch["deals"])
    trace = read(v12 / "trace.json")
    check(len(groups["v12_formal"]), trace["formal_unique_deals"], "v12_formal")
    check(len(groups["v12_train"]), trace["training_including_validation"], "v12_train")
    for path in sorted((PP / "fleet_v12_data/results").glob("*/jobs.json")):
        job = read(path)
        window("v12_fleet", job["start"], job["deals"])
    groups["v13_train"].update(row[0]["seed"] for row in records(v13 / "traces.gz"))
    for path in sorted((v13 / "dev").glob("*.jsonl")):
        groups["v13_dev"].update(row["games"][0]["seed"] for row in records(path))
    for path in [*v12.glob("*/timing.json"), v13 / "timing.json", *v14.glob("clock*.json"),
                 v14 / "heldtime.json", v14 / "packedtime.json"]:
        report = read(path)
        groups["timing"].update(row["seed"] for row in report.get("rows", report.get("samples", [])))
    league13 = PP / "league13_data"
    for name in ("protocol.json", "followup.json"):
        spec = read(league13 / name)
        for _, start, n in spec["pairs"]:
            window("league13", start, n)
        groups["league13"].update(spec.get("prefixes", []))

    # These windows are recorded only in the old preflight scripts. Reserve the
    # whole screening ranges, including skipped and unplayed deals.
    source(_LEAGUE / "round2/preflight.py")
    for start, n in [(707000001, 2048), (708200001, 3072), (707100001, 4096), (707300001, 8192)]:
        window("v12_dev_source_ranges", start, n)
    for start, n in [(961000001, 8), (962000001, 256), (963000001, 256), (966000001, 46),
                     (967000001, 5730), (968000001, 1300), (871000001, 96),
                     (891000001, 4096), (892000001, 4096)]:
        window("round1_and_opening_reservations", start, n)
    r2 = read(_LEAGUE / "round2/preflight.json")
    for name, n in r2["historical_groups"].items():
        if name != "v12_v13_formal_v14_fleet":
            check(len(groups[name]), n, name)
    check(len(set.union(*groups.values())), r2["previous_deals"], "round2 prior")
    for start, n in r2["windows"].values():
        window("round2", start, n)
    source(_LEAGUE / "round3/scan.py")
    window("round3_prior_reservation", 975600000, 7694)
    for start, n in read(_LEAGUE / "round3/preflight.json")["plan"].values():
        window("round3", start, n)
    # Rounds 4 and 12 reuse cohorts from 3 and 11 respectively.
    for i in range(6, 12):
        spec = read(_LEAGUE / f"round{i}/plan.json")
        for start in spec["batches"].values():
            window(f"round{i}", start, spec["scan_cap" if i == 6 else "cap"])
    source(_LEAGUE / "round13/public13.py")
    r13 = read(_LEAGUE / "round13/fresh.json")
    check(len(set.union(*groups.values())), r13["prior"], "round13 prior")
    window("round13", 996130001, 128)
    window("round13", 996140001, 768)
    check(len(groups["round13"]), r13["reserved"], "round13")

    # Additional recorded PP45 timing, endgame and paired development samples.
    for pattern in ("timing*.json", "cal-*.json", "budget-*.json"):
        for path in v12.glob(pattern):
            groups["v12_calibration"].update(r["seed"] for r in read(path)["rows"])
    for name in ("cal.json", "test.json"):
        groups["league13_prefixes"].update(read(league13 / name))
    groups["league13_prefixes"].update(int(Path(k).stem) for k in read(league13 / "source.json")["inputs"])
    side = PP / "side_v13/league"
    for name, size in [("plan.json", "deals"), ("adaptive-plan.json", "n")]:
        plan = read(side / name)
        window("league13_dev", plan["start"], plan[size])
    source(PP / "league13/supplement_check.py")
    window("league13_dev", 757070001, 1024)
    seeds = sorted(set.union(*groups.values()))
    return seeds, {k: len(v) for k, v in groups.items()}, sorted(sources)


def _hands(seed):
    # Two sorted 15-rank tuples give an exact 30-byte key, independent of turn.
    first, second = sorted(engine.deal(seed).hands)
    return bytes(first + second)


def _readonly(path):
    if not path.is_file():
        raise FileNotFoundError(f"Run prepare before checking PP45 history: {path}")
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def _identity():
    return dict(format=_FORMAT, rules=RULES, engine_sha256=sha256(Path(engine.__file__).read_bytes()).hexdigest())


def _metadata(db):
    row = db.execute("SELECT report FROM metadata").fetchone()
    saved = json.loads(row[0]) if row else None
    if not isinstance(saved, dict) or not isinstance(saved.get("hands"), int):
        raise ValueError("Missing PP45 history metadata")
    return saved


def _rows_digest(db):
    # SQLite's structural checks alone cannot detect a valid but edited row.
    digest = sha256()
    for seed, hands in db.execute("SELECT seed, hands FROM deals ORDER BY seed"):
        digest.update(seed.to_bytes(8, signed=True))
        digest.update(hands)
    return digest.hexdigest()


def prepare(home: Path) -> dict:
    """Build or verify the index. An interrupted refresh leaves any old snapshot intact."""
    seeds, groups, sources = _inventory()
    report = dict(**_identity(), seeds=len(seeds), groups=groups, sources=sources,
                  scope="PP45 including reserved windows through round 13. Groups can overlap.",
                  seed_sha256=sha256(json.dumps(seeds).encode()).hexdigest(), omissions=_OMISSIONS)
    path = home / "history.sqlite3"
    if path.is_file():
        try:
            with _readonly(path) as db:
                saved = _metadata(db)
                if (all(saved.get(k) == v for k, v in report.items())
                        and saved.get("rows_sha256") == _rows_digest(db)
                        and db.execute("PRAGMA integrity_check").fetchone() == ("ok",)):
                    return saved
        except (sqlite3.DatabaseError, ValueError):
            pass  # Recreate an unreadable cache only during explicit preparation.

    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=home, prefix=".history-", delete=False) as f:
        tmp = Path(f.name)
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TABLE deals(seed INTEGER PRIMARY KEY, hands BLOB NOT NULL CHECK(length(hands)=30))")
            db.executemany("INSERT INTO deals VALUES (?, ?)", ((s, _hands(s)) for s in seeds))
            db.execute("CREATE INDEX by_hands ON deals(hands)")
            report["hands"] = db.execute("SELECT count(DISTINCT hands) FROM deals").fetchone()[0]
            report["rows_sha256"] = _rows_digest(db)
            db.execute("CREATE TABLE metadata(report TEXT NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(report),))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return report


def overlaps(home: Path, seeds: list[int]) -> list[int]:
    """Return matching inputs in order, including repeats. Never create or refresh a DB."""
    with _readonly(home / "history.sqlite3") as db:
        saved = _metadata(db)
        if any(saved.get(k) != v for k, v in _identity().items()):
            raise ValueError("PP45 history version changed, run prepare")
        result = []
        for seed in seeds:
            if type(seed) is not int:
                raise ValueError("Expected an integer PP45 seed")
            # Random supports integers wider than SQLite's signed 64-bit key.
            key = seed if -(2**63) <= seed < 2**63 else None
            if db.execute("SELECT 1 FROM deals WHERE seed=? OR hands=? LIMIT 1",
                          (key, _hands(seed))).fetchone():
                result.append(seed)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare"])
    parser.add_argument("--home", type=Path, default=ROOT / "evolution/cache/field")
    print(json.dumps(prepare(parser.parse_args().home), indent=2))
