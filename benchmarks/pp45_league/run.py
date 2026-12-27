"""Run a bounded development shard or replay an existing one, with no shared writes."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import monotonic, process_time

ROOT = Path(__file__).resolve().parents[2]
PP = ROOT / "projects/pp45"
sys.path[:0] = [str(PP), str(ROOT)]
import numpy as np
from challenge.stats import verify, sign_test
from pp45.engine import deal
from pp45.player import View
from research.pp45_league.opening import Race, WIDTH, OPEN
from v12 import deep
from v13.compact import Specialist

OPPONENTS = ("deep", "specialist")
ARMS = ("control", "race")
STOP = os.environ.get("PP45_LEAGUE_STOP")
DEADLINE = datetime(2027, 1, 2, 5, 49, 14, tzinfo=timezone.utc).timestamp()


def check(end):
    if monotonic() >= end or (STOP and Path(STOP).exists()) or datetime.now().timestamp() >= DEADLINE:
        raise SystemExit("Stop or deadline. Exclude incomplete shard.")


def play(seed, race, specialist, end):
    """Memoize deterministic choices within one deal only. No timing claims."""
    start = deal(seed)
    initial = View.from_state(start)
    before = deep.load().counts["rollouts"]
    base = deep.choose(initial)
    cost = deep.load().counts["rollouts"] - before
    meta = race.opening(initial)
    if meta["rollouts"] != cost:
        raise ValueError("deep opening budget mismatch")
    cache = {("deep", initial): base}

    def game(arm, other, seat):
        state = start
        steps = []
        while state.winner is None:
            check(end)
            v = View.from_state(state)
            if not v.history and arm == "race" and seat == v.seat:
                i = meta["action"]
            elif len(v.actions) == 1:
                i = 0
            else:
                # Specialist calls deep verbatim with >3 enemy cards.
                special = other == "specialist" and seat != v.seat and v.opp_n <= 3
                key = ("specialist" if special else "deep", v)
                if key not in cache:
                    cache[key] = (specialist if special else deep.choose)(v)
                i = cache[key]
            if type(i) is not int or not 0 <= i < len(v.actions):
                raise ValueError("Illegal index")
            state = state.play(v.actions[i])
            steps.append(i)
        return dict(seed=seed, first=start.turn, seat=seat, steps=steps, winner=state.winner,
                    score=state.scores[seat], bombs=list(state.bombs), left=list(map(len, state.hands)))

    pairs = {o: {a: [game(a, o, seat) for seat in (0, 1)] for a in ARMS} for o in OPPONENTS}
    return dict(seed=seed, base=base, base_rollouts=cost, opening=meta, games=pairs)


def metric(values):
    x, counts = np.unique(values, return_counts=True)
    n = len(values)
    draws = np.random.default_rng(270116).multinomial(n, counts/n, 50000) @ x / n
    return dict(mean=float(np.mean(values)), ci95=np.quantile(draws, [.025, .975]).tolist(),
                ci8=np.quantile(draws, [.025/8, 1-.025/8]).tolist())


def summarize(rows, start, n):
    if [r["seed"] for r in rows] != list(range(start, start+n)):
        raise ValueError("Unexpected seed sequence")
    if len({tuple(sorted(deal(r["seed"]).hands)) for r in rows}) != n:
        raise ValueError("Repeated starting cards")
    report = {}
    for o in OPPONENTS:
        data = {}
        for arm in ARMS:
            pairs = [r["games"][o][arm] for r in rows]
            replay = verify(pairs)
            for r, pair in zip(rows, pairs, strict=True):
                if [(g["seed"], g["seat"]) for g in pair] != [(r["seed"], 0), (r["seed"], 1)]:
                    raise ValueError("Changed seat or deal")
                for g in pair:
                    change = arm == "race" and g["first"] == g["seat"]
                    expected = r["opening"]["action"] if change else r["base"]
                    if g["steps"][0] != expected or r["base_rollouts"] != r["opening"]["rollouts"]:
                        raise ValueError("First move or budget mismatch")
                    control = r["games"][o]["control"][g["seat"]]
                    if (not change or expected == r["base"]) and g != control:
                        raise ValueError("Non-intervention path changed")
            win = np.array([sum(g["winner"] == g["seat"] for g in p)/2 for p in pairs])
            net = np.array([sum(g["score"] for g in p)/2 for p in pairs])
            data[arm] = win, net
            sweeps = [int((win == w).sum()) for w in (1, .5, 0)]
            report.setdefault(o, {})[arm] = dict(win=metric(win), net=metric(net), sweeps=sweeps,
                sign_p=sign_test(sweeps[0], sweeps[-1]), replay=replay,
                shutouts=[sum(g["left"][g["seat"] ^ side] == 15 for p in pairs for g in p)
                          for side in (1, 0)],
                bombs=[sum(g["bombs"][g["seat"] ^ side] for p in pairs for g in p)
                       for side in (0, 1)])
        dw, dn = [a-b for a, b in zip(data["race"], data["control"], strict=True)]
        report[o]["delta"] = dict(win=metric(dw), net=metric(dn),
                                  wins=int(2*dw.sum()), points=int(2*dn.sum()))
    changed = [r for r in rows if r["opening"]["action"] != r["base"]]
    return dict(start=start, deals=n, games_per_arm=4*n,
                expanded=sum(len(r["opening"]["ids"]) == WIDTH for r in rows),
                changed=len(changed), outside_six=sum(r["opening"]["action"] in r["opening"]["ids"][6:]
                                                     for r in changed),
                opening_rollouts_each=sum(r["base_rollouts"] for r in rows), results=report)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.deals <= 2048 or not 1 <= args.seconds <= 1200:
        parser.error("Invalid shard size or timeout")
    t, c = monotonic(), process_time()
    end = t + args.seconds
    check(end)
    path, result = args.out / "games.jsonl", args.out / "summary.json"
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
        race, specialist = Race(), Specialist()
        with path.open("x") as f:
            for j in range(args.deals):
                check(end)
                row = play(args.start+j, race, specialist, end)
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if (j+1) % 64 == 0:
                    print(j+1, "deals", round(monotonic()-t, 2), "s", flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = summarize(rows, args.start, args.deals)
    summary["sha256"] = digest(path)
    if args.verify:
        if summary != json.loads(result.read_text())["report"]:
            raise ValueError("Report mismatch")
    else:
        out = dict(report=summary, wall_s=monotonic()-t, cpu_s=process_time()-c,
                   peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   python=sys.version, numpy=np.__version__, open_spec=OPEN,
                   source={str(p.relative_to(ROOT)):digest(p) for p in
                           [Path(__file__).resolve(), ROOT/"research/pp45_league/opening.py",
                            PP/"v13_data/protocol.json", PP/"v12_data/paired-k48/protocol.json"]})
        result.write_text(json.dumps(out, indent=2)+"\n")
    print(args.out, summary["changed"], "changes", summary["outside_six"], "outside six",
          round(monotonic()-t, 2), "s", flush=True)


if __name__ == "__main__":
    main()
