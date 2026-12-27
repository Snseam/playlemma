"""Independent action checks, complete referee replays and net-score decomposition."""
from random import Random
import json
from time import monotonic
from experiment import (locked, summary, Paired, Specialist, deep, deal, View, digest, end_at,
                        HERE, read, SOURCES, ROOT, check)
from latency import summarize as clock_summary
from test_paired import physical
from compact.nine import finish


def require(ok, why):
    if not ok:
        raise ValueError(why)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def parts(g):
    side = g["seat"]
    other = 1-side
    sign = 1 if g["winner"] == side else -1
    count = g["left"][1-g["winner"]]
    result = (sign*count if count != 15 else 0, sign*30 if count == 15 else 0,
              10*(g["bombs"][side]-g["bombs"][other]))
    require(sum(result) == g["score"], "Invalid score components")
    return result


def decompose(rows, opponent, delta):
    diffs = []
    for r in rows:
        games = r["games"][opponent]
        first = deal(r["seed"]).turn
        require(games["paired"][1-first] == games["control"][1-first], "Backhand changed")
        a, b = (games[k][first] for k in ("paired","control"))
        diff = [x-y for x,y in zip(parts(a), parts(b), strict=True)]
        dw = int(a["winner"] == first)-int(b["winner"] == first)
        diffs.append([r["seed"], dw, *diff])
    totals = [sum(d[k] for d in diffs) for k in range(1,5)]
    require(totals[0] == delta["wins"] and sum(totals[1:]) == delta["points"], "Wrong delta")
    return dict(improved=sum(d[1] > 0 for d in diffs), lost=sum(d[1] < 0 for d in diffs),
                score_changed=sum(sum(d[2:]) != 0 for d in diffs),
                win_delta=totals[0], ordinary=totals[1], shutout=totals[2], bomb=totals[3],
                biggest=sorted(diffs, key=lambda d:-abs(sum(d[2:])))[:5])


def live(r, actor, specialist, end):
    checked = 0
    # Recompute all eight games directly, without the arena's shared-decision shortcuts.
    for opponent, arms in r["games"].items():
        for arm, games in arms.items():
            for g in games:
                state = deal(r["seed"])
                for i in g["steps"]:
                    check(end)
                    v = View.from_state(state)
                    if len(v.actions) > 1:
                        if v.seat == g["seat"]:
                            fn = actor if arm == "paired" else deep.choose
                        else:
                            fn = specialist if opponent == "specialist" else deep.choose
                        require(fn(v) == i, (r["seed"], opponent, arm, len(state.history)))
                        checked += 1
                    state = state.play(v.actions[i])
    return checked


def main():
    begin = monotonic()
    end = end_at(180)
    actor, specialist = Paired(), Specialist()
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in SOURCES}
    result = dict(physical=physical(), games=0, actions=0, live_deals=[], live_calls=0,
                  candidate_checks=0, score_breakdown={})
    for name in ("pilot", "a", "b"):
        start, n = locked(name)
        folder = HERE/name
        path = folder/"games.jsonl"
        rows = records(path)
        saved = read(folder/"summary.json")
        info = summary(rows, start, n)
        require(info | {"sha256":digest(path)} == saved["report"], "Changed summary")
        require(hashes == saved["sources"], "Changed executable")
        result["score_breakdown"][name] = {}
        for opponent, arms in info["results"].items():
            for side in ("control","paired"):
                replay = arms[side]["replay"]
                result["games"] += replay["games"]
                result["actions"] += replay["actions"]
            result["score_breakdown"][name][opponent] = decompose(rows, opponent, arms["delta"])
        for r in rows:
            check(end)
            v = View.from_state(deal(r["seed"]))
            q = actor.root.infer(v, (), 0)[0]
            direct = finish(v, True)
            ids = [direct] if direct is not None else [
                i for i in sorted(range(len(q)), key=lambda i:-q[i]) if q[i] >= max(q)-.205][:6]
            m = r["opening"]
            require(ids == m["ids"], "Shortlist drift")
            if len(ids) > 1:
                def score(j):
                    return (m["net"][j]+1.8*m["signs"][j])/576 + 6*q[ids[j]], q[ids[j]]
                require(m["action"] == ids[max(range(len(ids)), key=score)], "Wrong prior/bonus")
            result["candidate_checks"] += 1
        rng = Random(270202)
        chosen = rng.sample(rows, 2)
        for change in (True, False):
            item = next((r for r in rows if (r["base"] != r["opening"]["action"]) == change), None)
            if item and item not in chosen:
                chosen.append(item)
        for r in chosen:
            result["live_calls"] += live(r, actor, specialist, end)
            result["live_deals"].append(r["seed"])
    clock = HERE/"clock/samples.jsonl"
    times = records(clock)
    require(clock_summary(times) | {"sha256":digest(clock)} == read(clock.parent/"summary.json")["report"],
            "Timing evidence mismatch")
    for r in Random(270203).sample(times, 6):
        v = View.from_state(deal(r["seed"]))
        for key, fn in (("deep",deep.choose), ("paired",actor), ("specialist",specialist)):
            check(end)
            require(fn(v) == r[key][2], "Timed action changed")
    result["clock_samples"] = len(times)
    result["clock_recalculated"] = 18
    result["elapsed_s"] = monotonic()-begin
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
