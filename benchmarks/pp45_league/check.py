"""Audit frozen sources, disjoint deals, game records and selected live decisions."""
import json
from pathlib import Path
from time import monotonic
from run import Race, Specialist, View, deep, digest, deal, PP, check, summarize
from clock import summarize as clock_summary
from audit import analyze, disagreements

HERE = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def frozen():
    path = PP/"v13_data/protocol.json"
    require(digest(path) == "2ed88376733cbf5ffc53be80d3246aa2195b4226fcb673f297dc511dc9e2d69c", path)
    spec = read(path)
    files = {**spec["files"], **deep.spec()["files"]}
    relevant = {k:v for k,v in files.items() if "/cache/" not in k}
    for name, expected in relevant.items():
        require(digest(PP/name) == expected, name)
    seeds = set()
    for mode in ("formal-pure", "formal-strict", "formal-time", "paired-k48"):
        for m in read(PP/"v12_data"/mode/"protocol.json")["spec"]["matches"]:
            seeds.update(range(m["seed"], m["seed"] + m["deals"]))
    for _, _, start, n in spec["tasks"]:
        seeds.update(range(start, start+n))
    for b in read(PP/"v14_data/fleet/manifest.json")["batches"].values():
        seeds.update(range(b["start"], b["end"]+1))
    return len(relevant), seeds


def live(row, race, specialist, end):
    # No game-runner cache, no shortcut based on Specialist's implementation.
    calls = 0
    for name, arms in row["games"].items():
        for arm, games in arms.items():
            for g in games:
                state = deal(row["seed"])
                for step in g["steps"]:
                    check(end)
                    view = View.from_state(state)
                    if len(view.actions) > 1:
                        if state.turn == g["seat"]:
                            actor = race if arm == "race" else deep.choose
                        else:
                            actor = specialist if name == "specialist" else deep.choose
                        require(actor(view) == step, (row["seed"], name, arm, len(state.history)))
                        calls += 1
                    state = state.play(view.actions[step])
    return calls


def main():
    end = monotonic()+180
    check(end)
    hashes, prior = frozen()
    race, specialist = Race(), Specialist()
    calls = actions = games = 0
    current = set()
    for folder, start, n in [("pilot", 961000001, 8), ("dev-a", 962000001, 256), ("dev-b", 963000001, 256)]:
        f = HERE/folder
        path = f/"games.jsonl"
        rows = lines(path)
        info = read(f/"summary.json")
        for k, expected in info["source"].items():
            require(digest(PP.parents[1]/k) == expected, k)
        report = summarize(rows, start, n)
        require(dict(report, sha256=digest(path)) == info["report"], folder)
        current.update(range(start, start+n))
        for both in report["results"].values():
            for arm in ("control", "race"):
                actions += both[arm]["replay"]["actions"]
                games += both[arm]["replay"]["games"]
        changed = next(r for r in rows if r["base"] != r["opening"]["action"])
        same = next(r for r in rows if r["base"] == r["opening"]["action"])
        for row in (changed, same):
            calls += live(row, race, specialist, end)
    clock = read(HERE/"clock/summary.json")
    sample = HERE/"clock/samples.jsonl"
    rows = lines(sample)
    require(len(rows) == 1200 and [r["seed"] for r in rows] == list(range(968000101, 968001301)), "clock seeds")
    require(clock_summary(rows) == clock["summary"] and digest(sample) == clock["sha256"], "clock")
    require(all(r["deep"][2] == r["specialist"][2] for r in rows), "Specialist opening")
    current.update(range(968000001, 968001301))
    def cards(seed):
        return tuple(sorted(deal(seed).hands))
    hands = set(map(cards, current))
    require(len(hands) == len(current) == 1820, "duplicate new deals")
    require(not prior.intersection(current) and not any(cards(i) in hands for i in prior), "older deal")
    originals = list(disagreements())
    for folder, n, domain, cases in (("audit-pilot", 2, "pilot", originals[:2]),
                                      ("audit", 48, "matched", originals)):
        f = HERE/folder
        path = f/"paths.jsonl"
        report = analyze(lines(path), cases, n, domain, end)
        require(dict(report, sha256=digest(path)) == read(f/"summary.json")["report"], folder)
    print(json.dumps(dict(frozen_files=hashes, previous_unique_seeds=len(prior), new_unique_deals=len(hands),
           overlap=0, replayed_games=games, actions=actions, live_deals=6, live_decisions=calls,
           clock_samples=len(rows), diagnostic_replays=report["replayed"]), indent=2))


if __name__ == "__main__":
    main()
