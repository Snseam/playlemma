"""Post hoc attribution for the frozen main duel. No fitting or checkpoint selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .arena import ARMS, SHAPE, arena
from .train import BONUSES, HERE, REPEATS, deal, digest, quad, save, scores
from .trial import PRIMARY, RESULTS, TEST, rounded

REPORT = HERE / "breakdown.json"


def components(end, seat, b):
    other = 1 - seat
    sign = 1 if end.winner == seat else -1
    left = len(end.hands[1 - end.winner])
    bonus = b * (end.bombs[seat] - end.bombs[other])
    raw = sign * left
    extra = sign * 15 if left == 15 else 0
    if raw + extra + bonus != scores(end, b)[seat]:
        raise ValueError("Settlement mismatch")
    return np.array((raw, extra, bonus, int(sign > 0)), dtype=np.int64)


def chunk(first):
    sums = np.zeros((len(BONUSES), 8), dtype=np.int64)
    for seed in range(first, first + 2048):
        start = deal(seed)
        for seat, hand in enumerate(start.hands):
            if not quad(hand):
                continue
            ends = arena().games(start, seat, "zero")
            for j, b in enumerate(BONUSES):
                base = j * SHAPE[1] * SHAPE[2]
                ref = ends[base]
                ix = base + ARMS.index(PRIMARY) * SHAPE[2]
                for end in ends[ix:ix + SHAPE[2]]:
                    if end.history == ref.history:
                        continue
                    delta = components(end, seat, b) - components(ref, seat, b)
                    gain = int(delta[:3].sum())
                    sums[j, :4] += delta
                    sums[j, 4:] += (int(gain > 0), int(gain < 0), max(gain, 0), min(gain, 0))
    return sums


def describe(values, n):
    raw, extra, bonus, win, up, down, won, lost = map(int, values)
    assert raw + extra + bonus == won + lost
    return dict(net=rounded((won + lost) / n), win_change=rounded(win / n),
                remaining=rounded(raw / n), shutout_extra=rounded(extra / n),
                bombs=rounded(bonus / n), gains=up, losses=down,
                total_positive=won, total_negative=lost)


def run(check, jobs):
    start, n = TEST
    assert n % 2048 == 0
    if not check and REPORT.exists():
        raise FileExistsError(REPORT)
    frozen = json.loads(RESULTS.read_bytes())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        totals = sum(pool.map(chunk, range(start, start + n, 2048)))
    per = n * 2 * len(REPEATS)
    overall = describe(totals.sum(axis=0), per * len(BONUSES))
    split = {str(b): describe(row, per) for b, row in zip(BONUSES, totals, strict=True)}
    if (overall["net"] != frozen["primary"]["mean"] or
            overall["win_change"] != frozen["against"]["zero"][PRIMARY]["win"]["mean"] or
            any(v["net"] != frozen["duel_by_bonus"][k][PRIMARY]["mean"] for k, v in split.items())):
        raise ValueError("Duel mismatch")
    report = dict(main=digest(RESULTS), source=digest(HERE / "breakdown.py"),
                  overall=overall, by_bonus=split)
    if check:
        if json.loads(REPORT.read_bytes()) != report:
            raise ValueError("Breakdown changed")
    else:
        save(REPORT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
