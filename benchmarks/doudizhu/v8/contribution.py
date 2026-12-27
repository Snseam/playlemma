"""Retrospective paired V8.1 vs V7 against ResNet. Independent from both league gates."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic

from benchmarks.doudizhu import championship, paired, v7_audit, v7_local, v7_verify
from benchmarks.doudizhu.v8 import league

LOG = league.DIR / "without_advisor.jsonl.gz"
REPORT = league.DIR / "contribution.json"


def paths(records):
    return [(r["seed"], s) for r in records for s,g in enumerate(r["pair"])
            if g["overrides"].get("win_advisor", 0)]


def run(records, folder, stop, deadline):
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    signal.alarm(480)
    folder.mkdir(exist_ok=True)
    log = folder / "replay.jsonl"
    queue = paths(records)
    done = [json.loads(r) for r in log.read_bytes().splitlines()] if log.exists() else []
    if [(r["seed"],r["side"]) for r in done] != queue[:len(done)]:
        raise ValueError("non-contiguous resumable branch log")
    with log.open("a", buffering=1) as out, (folder / "monitor.jsonl").open("a", buffering=1) as monitor:
        started = monotonic()
        for i, (seed, side) in enumerate(queue[len(done):]):
            league.alive(stop, deadline)
            if i % 16 == 0:
                sample = v7_local.snapshot()
                print(json.dumps(sample), file=monitor)
                if sample["load"] > 24 or sample["rss_peak_mib"] > 1000:
                    raise SystemExit("resource cap")
            fresh = championship.match(seed, "ResNet", side)
            print(json.dumps(dict(seed=seed, side=side, game=fresh), separators=(",", ":")), file=out)
            if (i+1) % 256 == 0:
                print("replayed", len(done)+i+1, flush=True)
        print(json.dumps(v7_local.snapshot()), file=monitor)
    print("finished", len(queue), "last batch seconds", round(monotonic()-started, 3))


def compare(records, raw):
    paired_records = list(map(json.loads,raw.splitlines()))
    if [(r["seed"], r["side"]) for r in paired_records] != paths(records):
        raise ValueError("a modified game is missing or duplicated")
    alternate = {(r["seed"],r["side"]): r["game"] for r in paired_records}
    counts, net, wins, baseline_w, baseline_n = Counter(), [], [], [], []
    for row in records:
        seed = row["seed"]
        dw = dn = bw = bn = 0
        for side, new in enumerate(row["pair"]):
            base = alternate.get((seed,side), new)
            if base is not new:
                v7_audit.replay(seed, "ResNet", side, base)
                if base["actions"] == new["actions"]:
                    raise ValueError("advisor intervened without changing any move")
            old_score, score = [(1-2*side)*g["scores"][seed % 3] for g in (base,new)]
            bw += old_score > 0
            bn += old_score
            dw += int(score > 0) - int(old_score > 0)
            dn += score - old_score
            counts["loss_to_win"] += old_score < 0 < score
            counts["win_to_loss"] += old_score > 0 > score
            role = "farmers" if side else "landlord"
            counts[role+"_wins_change"] += int(score > 0) - int(old_score > 0)
            counts[role+"_points_change"] += score - old_score
        net.append(dn)
        wins.append(dw)
        baseline_n.append(bn)
        baseline_w.append(bw)
    return dict(deals=len(records), replayed=len(alternate), unchanged=2*len(records)-len(alternate),
                changes=counts, v7_wp=v7_verify.estimate(baseline_w), v7_net=v7_verify.estimate(baseline_n),
                delta_wp=v7_verify.estimate(wins), delta_net=v7_verify.estimate(net),
                replay_sha256=sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run","archive","check"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--stop", type=Path)
    parser.add_argument("--deadline", type=int)
    args = parser.parse_args()
    league.verify()
    rows, batches = league.archived("primary", replay=False)
    if batches != json.loads((league.DIR / "primary.json").read_bytes())["batches"]:
        raise ValueError("changed primary sample")
    if args.mode == "run":
        if LOG.exists() or not args.deadline or args.stop is None:
            raise ValueError("already archived, or missing stop conditions")
        run(rows, args.folder, args.stop, args.deadline)
    elif args.mode == "archive":
        raw = (args.folder / "replay.jsonl").read_bytes()
        observations = list(map(json.loads, (args.folder / "monitor.jsonl").read_bytes().splitlines()))
        result = dict(comparison=compare(rows,raw), resources=v7_audit.resources(observations))
        with LOG.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
        with REPORT.open("x") as f:
            f.write(paired.dumps(result))
        print(paired.dumps(result))
    elif compare(rows,gzip.decompress(LOG.read_bytes())) != json.loads(REPORT.read_bytes())["comparison"]:
        raise ValueError("different ablation result")
    else:
        print("verified", len(rows), "paired comparisons")
