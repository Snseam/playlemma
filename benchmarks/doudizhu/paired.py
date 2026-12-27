"""Frozen out-of-sample matches, with both teams exchanged on the identical deal."""
import argparse
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from benchmarks.doudizhu import challenge, douzero, rlcard_v1, weights
from engines.doudizhu import compact, ensemble, player, proof
from projects.doudizhu import rules

HERE = Path(__file__).resolve().parent
LOCK = HERE / "paired_protocol.json"
LOG = HERE / "paired.jsonl"
REPORT = HERE / "paired.json"
SERIES = (
    ("v4", "v2", True, 63000001, 256),
    ("v4", "RLCard", False, 64000001, 256),
    ("v4", "ADP", False, 65000001, 128),
    ("v5", "ADP", False, 66000001, 1024),
    ("v5", "WP", False, 67000001, 1024),
)


def dumps(x):
    return json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def manifest():
    sources = [Path(m.__file__) for m in (rules, player, compact, proof, ensemble, challenge,
                                           douzero, rlcard_v1, weights)]
    sources.extend((Path(__file__), compact.WEIGHTS, HERE / "douzero_files.json"))
    return {
        "series_candidate_opponent_auction_seed_count": SERIES,
        "rules": rules.VERSION,
        "development": [62000001, 62000064],
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
        "hypothesis": "Per comparison, lower 95% bounds above 0.5 (WP) and 0 (team net).",
        "ci": "1.96 * SE of per-deal two-game means. No family-wise correction.",
        "auction": "Both call by V2 when true. Otherwise seed modulo 3 bids 1, others pass.",
        "metrics": "One point per team win, 0.5 per draw. Team sum of DDZ54 scores with spring.",
        "cost": "One process. No equal time constraint. Policy call includes inference and search.",
    }


def _estimate(xs):
    avg = fmean(xs)
    half = 1.96 * stdev(xs) / sqrt(len(xs))
    return dict(mean=round(avg, 7), ci95=[round(avg - half, 7), round(avg + half, 7)])


def summary(records):
    wp, points, original = [], [], []
    totals, decisions = [0, 0], [0, 0]
    landlord_wins = farmer_wins = draws = 0
    for pair in records:
        landlord = pair[0]["landlord"]
        if pair[1]["landlord"] != landlord:
            raise ValueError("contracts differ")
        if landlord is None:
            draws += 1
            wp.append(0.5)
            points.append(0)
            original.append(0)
            continue
        a = pair[0]["scores"][landlord]
        b = -pair[1]["scores"][landlord]
        landlord_wins += a > 0
        farmer_wins += b > 0
        wp.append(((a > 0) + (b > 0)) / 2)
        points.append((a + b) / 2)
        original.append(sum((1 if value > 0 else -1) * 2 ** game["bombs"]
                            for value, game in zip((a, b), pair)) / 2)
        for side, game in enumerate(pair):
            if sum(game["scores"]) != 0:
                raise ValueError("nonzero score sum")
            for j in (0, 1):
                totals[j] += game["time_ns"][j ^ side]
                decisions[j] += game["turns"][j ^ side]
    win, net = _estimate(wp), _estimate(points)
    return {"deals": len(records), "games": 2 * len(records), "draw_deals": draws,
            "landlord_wins": landlord_wins, "farmer_wins": farmer_wins,
            "win_credit": win, "team_net": net, "bomb_only_signed_points": _estimate(original),
            "mean_us_candidate_opponent": [round(t / n / 1e3, 3) for t, n in zip(totals, decisions)],
            "decisions_candidate_opponent": decisions,
            "passed": win["ci95"][0] > 0.5 and net["ci95"][0] > 0}


def run(save, rerun):
    if LOCK.read_text() != dumps(manifest()):
        raise ValueError("inputs changed since freeze")
    if save and (LOG.exists() or REPORT.exists()):
        raise FileExistsError("refusing to replace the frozen sample")
    if save or rerun:
        for group in ("ADP", "WP"):
            for role in douzero.ROLES:
                douzero.load(group, role)
        compact.load()
    old = iter(()) if save else iter(LOG.read_text().splitlines())
    rows, reports = [], []
    for name, rival, auction, first, count in SERIES:
        pairs = []
        for seed in range(first, first + count):
            previous = None if save else json.loads(next(old))
            pair = challenge.duplicate(seed, name, rival, previous["pair"] if previous else None,
                                       rerun, auction)
            row = dict(candidate=name, rival=rival, seed=seed, pair=pair)
            if previous is not None and previous != row:
                raise ValueError("archive mismatch")
            pairs.append(pair)
            rows.append(json.dumps(row, separators=(",", ":")) + "\n")
        stats = dict(candidate=name, rival=rival, auction=auction, **summary(pairs))
        print(stats, flush=True)
        reports.append(stats)
    log = "".join(rows)
    report = dumps(dict(sha256=sha256(log.encode()).hexdigest(), results=reports))
    if save:
        LOG.write_text(log)
        REPORT.write_text(report)
    elif log != LOG.read_text() or report != REPORT.read_text():
        raise ValueError("trace or report mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze", "run", "check", "rerun"):
        cmd.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        with LOCK.open("x") as f:
            f.write(dumps(manifest()))
    else:
        run(args.run, args.rerun)


if __name__ == "__main__":
    main()
