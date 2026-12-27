"""V8.1 fixed replication series. Each action is chosen from an acting seat's public view."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import signal
import sys
from time import time
from unittest.mock import patch

from benchmarks.doudizhu import championship, paired, v7_audit, v7_local, v7_lock, v7_verify
from benchmarks.doudizhu.v8 import diagnose, guarded

HERE = Path(__file__).resolve().parent
DIR = HERE / "evidence"
LOCK = DIR / "protocol.json"
# This is a new experiment, never an extension of the previous V7 series.
SCHEDULE = {"ResNet": (84000001,4096), "PerfectDou": (84010001,1024),
            "FPDou-score": (84010001,1024), "FPDou-winrate": (84010001,2048)}


def protocol():
    files = ["v8/"+f+".py" for f in ("guarded","policy","league","diagnose","development","ablation")]
    files += ["v7_local.py","v7_audit.py","v7_verify.py","apple/bridge.py","apple/DiskHost.swift",
              "apple/init","apple/prepare.py","v8/v8dev.jsonl.gz","v8/v81dev.jsonl.gz"]
    return dict(name="V8.1", inherited_protocol=v7_lock.digest(v7_lock.LOCK),
                development=[[83000001,83000016],[83001001,83001256]],
                schedule={k:list(v) for k,v in SCHEDULE.items()}, primary="ResNet",
                continuation="Run the remaining, disjoint, transfer suite only after a full primary pass.",
                metric="Identical to V7. Both 95% lower bounds >50% WP and >0 team net. "
                       "1.96 times SE over equal-weight two-game deal means. No sample extension. "
                       "No family-wise correction or intermediate result-based decisions.",
                model="Only the currently acting player's View. No opponent, seed or unseen hands. "
                      "V7 constraints first. Among close single-token actions, consult FPDou. "
                      "Retain base choice if either action is a bomb or rocket.",
                budget="Mac single process priority 19. Up to 1200 seconds per batch. "
                       "No forced equal latency. Record cold starts and consult time.",
                sha256={f:v7_lock.digest(HERE.parent/f) for f in files})


def verify():
    v7_lock.verify(Path(championship.__file__))
    if json.loads(LOCK.read_text()) != protocol():
        raise ValueError("changed inputs")


def tasks(stage):
    return [(s,rival) for rival,(start,n) in SCHEDULE.items()
            if (rival=="ResNet")== (stage=="primary") for s in range(start, start+n)]


def alive(stop, deadline):
    if stop.exists() or time() >= deadline:
        raise SystemExit("stopped before next pair")


def run(stage, out, count, stop, deadline):
    if sys.platform != "darwin" or not 1 <= count <= 1600:
        raise ValueError("invalid host or batch size")
    if stage != "primary" and not json.loads((DIR/"primary.json").read_text())["results"]["ResNet"]["passed"]:
        raise ValueError("primary did not pass")
    queue = tasks(stage)
    cursor = len(archived(stage, replay=False)[0])
    if cursor+count > len(queue):
        raise ValueError("batch outside protocol")
    alive(stop, deadline)
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    def timeout(*_):
        raise TimeoutError("batch deadline")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600 if stage!="primary" else 1100)
    if os.getloadavg()[0] > 24:
        raise SystemExit("host busy")
    out.mkdir()
    with ExitStack() as stack, (out/"games.jsonl").open("x", buffering=1) as games, (
            out/"monitor.jsonl").open("x", buffering=1) as monitor:
        stack.enter_context(patch.object(championship.v7, "Policy", new=guarded.Policy))
        print(json.dumps(v7_local.snapshot()), file=monitor)
        if any(r == "PerfectDou" for s,r in queue[cursor:cursor+count]):
            from benchmarks.doudizhu.apple.bridge import Guest
            guest = Guest()
            stack.callback(guest.close)
            stack.enter_context(patch.object(championship,"codec",new=lambda:guest))
        for i,pair in enumerate(queue[cursor:cursor+count]):
            alive(stop, deadline)
            if i % 16 == 0:
                r = v7_local.snapshot()
                print(json.dumps(r), file=monitor)
                if r["load"] > 24 or r["rss_peak_mib"] > 1000:
                    raise SystemExit("host resource cap")
            event = championship.duplicate(pair)
            print(json.dumps(event, separators=(",",":")), file=games)
            if (i+1)%128 == 0:
                print("completed pairs", i+1, flush=True)
        print(json.dumps(v7_local.snapshot()), file=monitor)


def validate(stage, rows, cursor, replay=True):
    expected = tasks(stage)[cursor:cursor+len(rows)]
    if not rows or [(row["seed"],row["rival"]) for row in rows] != expected:
        raise ValueError("records out of schedule")
    for row in rows:
        if len(row["pair"]) != 2:
            raise ValueError("incomplete pair")
        if replay:
            for side,game in enumerate(row["pair"]):
                diagnose.audit_game(row["seed"], row["rival"],side,game)


def archived(stage, replay=True):
    records, metadata = [], []
    for path in sorted(DIR.glob(f"{stage}-*.json")):
        meta = json.loads(path.read_text())
        raw = gzip.decompress(path.with_suffix(".games.jsonl.gz").read_bytes())
        obs = gzip.decompress(path.with_suffix(".monitor.jsonl.gz").read_bytes())
        rows = list(map(json.loads,raw.splitlines()))
        if meta != describe(raw,obs,len(records)):
            raise ValueError("record or monitor digest mismatch")
        validate(stage, rows,len(records),replay)
        records.extend(rows)
        metadata.append(meta)
    return records,metadata


def describe(raw, obs, offset):
    return dict(offset=offset, pairs=len(raw.splitlines()), protocol=v7_lock.digest(LOCK),
                games_sha256=sha256(raw).hexdigest(), monitor_sha256=sha256(obs).hexdigest(),
                resources=v7_audit.resources(list(map(json.loads,obs.splitlines()))))


def ingest(stage, out):
    cursor = len(archived(stage, replay=False)[0])
    raw, obs = [(out/(f+".jsonl")).read_bytes() for f in ("games","monitor")]
    rows = list(map(json.loads,raw.splitlines()))
    validate(stage, rows,cursor)
    meta = describe(raw, obs,cursor)
    dest = DIR / f"{stage}-{cursor:05}"
    for suffix, data in ((".games.jsonl.gz",raw),(".monitor.jsonl.gz",obs)):
        with dest.with_suffix(suffix).open("xb") as f:
            f.write(gzip.compress(data,mtime=0))
    with dest.with_suffix(".json").open("x") as f:
        f.write(paired.dumps(meta))
    print(meta)


def calculate(stage):
    records, metadata = archived(stage)
    print("audited",len(records),"/",len(tasks(stage)),flush=True)
    if len(records) != len(tasks(stage)):
        raise ValueError("incomplete pre-registered series")
    results = {}
    for name in sorted({r["rival"] for r in records}):
        rows = [r for r in records if r["rival"] == name]
        r = v7_audit.aggregate(rows)
        w, p = [], []
        for row in rows:
            i = row["seed"]%3
            g,h = row["pair"]
            a = g["scores"][i]
            b = sum(t for j,t in enumerate(h["scores"]) if j != i)
            w.append((a>0) + (b>0))
            p.append(a+b)
        if v7_verify.estimate(w) != r["win_credit"] or v7_verify.estimate(p) != r["team_net"]:
            raise ArithmeticError("two independent score calculations disagree")
        results[name] = r
    return dict(stage=stage, protocol=v7_lock.digest(LOCK), results=results,
                elapsed_s=round(sum(m["resources"]["elapsed_s"] for m in metadata),2),
                passed=all(r["passed"] for r in results.values()), games=len(records)*2,batches=metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze","run","ingest","check","finalize","partial"])
    p.add_argument("stage", nargs="?", choices=["primary","transfer"], default="primary")
    p.add_argument("--directory",type=Path)
    p.add_argument("--count",type=int)
    p.add_argument("--stop",type=Path)
    p.add_argument("--deadline",type=int)
    args = p.parse_args()
    if args.mode == "freeze":
        v7_lock.verify()
        DIR.mkdir(exist_ok=True)
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print(v7_lock.digest(LOCK))
    verify()
    if args.mode=="run":
        run(args.stage,args.directory,args.count,args.stop,args.deadline)
    elif args.mode=="ingest":
        ingest(args.stage,args.directory)
    elif args.mode=="partial":
        print(len(archived(args.stage)[0]),"/",len(tasks(args.stage)))
    elif args.mode in ("check","finalize"):
        report = calculate(args.stage)
        path = DIR/(args.stage+".json")
        if args.mode=="finalize":
            with path.open("x") as f:
                f.write(paired.dumps(report))
        elif json.loads(path.read_text()) != report:
            raise ValueError("changed report")
        print(paired.dumps(report))
