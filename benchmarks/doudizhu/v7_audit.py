"""Replay a whole fixed sample, including partial acquisition, without the external models."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_lock
from projects.doudizhu.rules import TRUMPS, deal, settle

HERE = v7_lock.LOCK.parent
DIR = HERE / "batches"


def shared(move):
    # Verified exhaustively against the 27,472-key upstream action map in test_v7.
    return len(move.cards) <= 2 or move.cards[-2:] != (13, 14)


def replay(seed, rival, side, game, rerun=False):
    g = deal(seed)
    while g.landlord is None:
        g = g.step(int(g.turn == seed % 3))
    turns, excluded = [0, 0], [0, 0]
    for i in game["actions"]:
        team = int(g.turn != g.landlord)
        moves = g.actions()
        if rival == "PerfectDou":
            excluded[team] += sum(not shared(m) for m in moves)
            if not shared(moves[i]):
                raise ValueError("played a move outside the shared vocabulary")
        g = g.step(i)
        turns[team] += 1
    if (g.turn is not None or g.landlord != game["landlord"] or g.bid != 1
            or turns != game["turns"] or excluded != game["excluded"]
            or sum(m.kind in TRUMPS for _, m in g.history) != game["bombs"]
            or settle(g)["scores"] != game["scores"] or sum(game["scores"]) != 0):
        raise ValueError(f"invalid {seed}/{rival}/side{side} adjudication")
    if (len(game["time_ns"]) != 2 or any(type(t) is not int or t <= 0 for t in game["time_ns"])
            or set(game["overrides"]) - {"finish", "proof", "locked_multiplier"}
            or any(type(n) is not int or n < 0 for n in game["overrides"].values())
            or sum(game["overrides"].values()) > turns[side]):
        raise ValueError("invalid telemetry")
    if rerun:
        from benchmarks.doudizhu.championship import match
        fresh = match(seed, rival, side)
        fresh["time_ns"] = game["time_ns"]
        if game != fresh:
            raise ValueError(f"model replay differed at {seed}/{rival}/side{side}")


def audit_rows(rows, rerun=False):
    first, last = rows[0]["seed"], rows[-1]["seed"]
    if not v7_lock.FIRST <= first <= last < v7_lock.FIRST + max(v7_lock.SCHEDULE.values()):
        raise ValueError("seed outside acceptance sample")
    expected = [(seed, name) for seed in range(first, last+1) for name in v7_lock.rivals(seed)]
    if [(r["seed"], r["rival"]) for r in rows] != expected:
        raise ValueError("missing, duplicate, or out-of-order records")
    for r in rows:
        if len(r["pair"]) != 2:
            raise ValueError("missing counterpart")
        for side, game in enumerate(r["pair"]):
            replay(r["seed"], r["rival"], side, game, rerun)
    return first, last


def resources(records):
    before, after = records[0], records[-1]
    elapsed = after["at"] - before["at"]
    if before.get("platform") == "macOS":
        if elapsed <= 0 or any(r["priority"] != 19 or r.get("platform") != "macOS" for r in records):
            raise ValueError("invalid local telemetry")
        return dict(platform="macOS", python=before["python"], samples=len(records),
                    elapsed_s=round(elapsed, 2), peak_load=max(r["load"] for r in records),
                    rss_peak_mib=max(r["rss_peak_mib"] for r in records), priority=before["priority"],
                    cpu_s=round(after["cpu_s"]-before["cpu_s"], 2))
    if elapsed <= 0 or any(r["workers"] or not r["listeners"] for r in records):
        raise ValueError("CI or invalid monitoring interval")
    return dict(samples=len(records), elapsed_s=round(elapsed, 2),
                ci_peak=max(r["workers"] for r in records),
                min_available_mib=min(r["available"] for r in records),
                min_disk_mib=min(r["disk"] for r in records),
                peak_load=max(r["load"] for r in records),
                host_busy_pct=round(100*(after["busy"]-before["busy"])/(after["total"]-before["total"]), 2))


def ingest(raw, workers):
    if not 1 <= workers <= 16:
        raise ValueError("worker count outside the CPU budget")
    buf = (raw / "games.jsonl").read_bytes()
    monitor = (raw / "monitor.jsonl").read_bytes()
    rows = [json.loads(r) for r in buf.splitlines()]
    first, last = audit_rows(rows)
    resources([json.loads(r) for r in monitor.splitlines()])
    for meta in DIR.glob("*.json"):
        old = json.loads(meta.read_text())
        if old["first"] <= last and old["last"] >= first:
            raise ValueError("refuse to replace registered evidence")
    DIR.mkdir(exist_ok=True)
    p = DIR / str(first)
    record = dict(first=first, last=last, workers=workers, pairs=len(rows),
                  protocol=v7_lock.digest(v7_lock.LOCK),
                  games_sha256=sha256(buf).hexdigest(), monitor_sha256=sha256(monitor).hexdigest())
    for suffix, data in ((".games.jsonl.gz", buf), (".monitor.jsonl.gz", monitor)):
        with p.with_suffix(suffix).open("xb") as stream:
            stream.write(gzip.compress(data, mtime=0))
    with p.with_suffix(".json").open("x") as stream:
        stream.write(paired.dumps(record))
    print(record)


def aggregate(rows):
    stats = paired.summary([r["pair"] for r in rows])
    counters, filtered = Counter(), [0, 0]
    any_change = 0
    by_role, patterns = [[], []], Counter()
    for row in rows:
        wins = []
        for side, g in enumerate(row["pair"]):
            score = g["scores"][g["landlord"]] * (1 if side == 0 else -1)
            by_role[side].append(score)
            wins.append(score > 0)
            for team in (0, 1):
                filtered[side ^ team] += g["excluded"][team]
            counters.update(g["overrides"])
            any_change += bool(g["overrides"])
        patterns[str(sum(wins))] += 1
    return {**stats, "overrides": dict(counters), "games_with_override": any_change,
            "wins_per_pair": dict(patterns),
            "net_by_role": {key: paired._estimate(values)
                            for key, values in zip(("landlord", "farmers"), by_role)},
            "removed_actions_candidate_opponent": filtered}


def check(rerun=False, require_full=False):
    v7_lock.verify()
    groups = defaultdict(list)
    batches = []
    cursor = v7_lock.FIRST
    for p in sorted(DIR.glob("*.json")):
        record = json.loads(p.read_text())
        games = gzip.decompress(p.with_suffix(".games.jsonl.gz").read_bytes())
        monitor = gzip.decompress(p.with_suffix(".monitor.jsonl.gz").read_bytes())
        if (record["protocol"] != v7_lock.digest(v7_lock.LOCK)
                or record["games_sha256"] != sha256(games).hexdigest()
                or record["monitor_sha256"] != sha256(monitor).hexdigest()
                or not 1 <= record["workers"] <= 16):
            raise ValueError(f"invalid inputs for {p}")
        rows = [json.loads(r) for r in games.splitlines()]
        with ExitStack() as ctx:
            if rerun and sys.platform == "darwin" and any(r["rival"] == "PerfectDou" for r in rows):
                from benchmarks.doudizhu import championship
                from benchmarks.doudizhu.apple.bridge import Guest
                os.setpriority(os.PRIO_PROCESS, 0, 19)
                guest = Guest()
                ctx.callback(guest.close)
                ctx.enter_context(patch.object(championship, "codec", new=lambda: guest))
            first, last = audit_rows(rows, rerun)
        if (first < cursor or (require_full and first != cursor)
                or first != record["first"] or last != record["last"]
                or record["pairs"] != len(rows)):
            raise ValueError("non-contiguous batch or sample mismatch")
        cursor = last+1
        for r in rows:
            groups[r["rival"]].append(r)
        batches.append({**record, **resources([json.loads(r) for r in monitor.splitlines()])})
    counts = {name: len(groups[name]) for name in v7_lock.SCHEDULE}
    print("audited pairs", counts, flush=True)
    if counts != v7_lock.SCHEDULE:
        if require_full:
            raise ValueError("scheduled matches are incomplete")
        return
    results = {r: aggregate(groups[r]) for r in v7_lock.SCHEDULE}
    report = dict(protocol=v7_lock.digest(v7_lock.LOCK), results=results, batches=batches,
                  games=2*sum(counts.values()), elapsed_s=round(sum(b["elapsed_s"] for b in batches), 2),
                  all_passed=all(g["passed"] for g in results.values()))
    print(paired.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--ingest", type=Path, help="archive a completed guard output directory")
    action.add_argument("--partial", action="store_true", help="verify completed batches without estimating outcomes")
    action.add_argument("--finalize", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--rerun", action="store_true")
    parser.add_argument("--workers", type=int)
    cli = parser.parse_args()
    v7_lock.verify()
    if cli.ingest:
        ingest(cli.ingest, cli.workers or 0)
    else:
        result = check(cli.rerun, not cli.partial)
        target = HERE / "report.json"
        if cli.finalize:
            with target.open("x") as f:
                f.write(paired.dumps(result))
        elif not cli.partial and target.read_text() != paired.dumps(result):
            raise ValueError("changed report")
