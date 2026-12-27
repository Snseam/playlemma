"""Post-selection diagnostic, with fresh conditional deals for each changed opening."""
import argparse
import ctypes as C
import json
from pathlib import Path
from random import Random
from time import monotonic, process_time
from run import Race, View, check, deal, deep, digest, metric, np, PP
from pp45.engine import DECK, State, remove, show
from v12.accelerator import WEIGHTS

HERE = Path(__file__).resolve().parent
SMALL_SHA = "7ed04df6ae849e28214c922231b9108a7cd7989935344b4b1911ce5f9dc541a5"
FAST_N = 2048


def disagreements():
    for folder in ("dev-a", "dev-b"):
        path = HERE/folder/"games.jsonl"
        if digest(path) != json.loads((path.parent/"summary.json").read_text())["report"]["sha256"]:
            raise ValueError("Changed development inputs")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["base"] != r["opening"]["action"]:
                yield r


def worlds(view, count, domain):
    rng = Random("league1/" + domain + "/" + show(view.hand))
    pool = remove(DECK, view.hand)
    return [tuple(sorted(rng.sample(pool, 15))) for _ in range(count)]


def continuation(state, first, end, steps=None):
    trajectory = []
    seat = state.turn
    while state.winner is None:
        check(end)
        view = View.from_state(state)
        if steps is not None:
            i = steps[len(trajectory)]
        elif not trajectory:
            i = first
        else:
            i = 0 if len(view.actions) == 1 else deep.choose(view)
        if type(i) is not int or not 0 <= i < len(view.actions):
            raise ValueError("Invalid continuation")
        trajectory.append(i)
        state = state.play(view.actions[i])
    if trajectory[0] != first or steps is not None and steps != trajectory:
        raise ValueError("Wrong forced lead or terminal")
    return dict(steps=trajectory, net=state.scores[seat], win=int(seat == state.winner))


def hypothetical(v, hand):
    hands = (v.hand, hand) if v.seat == 0 else (hand, v.hand)
    return State(hands, v.seat)


def fast(race, buf, v, ids, hands):
    if not race.roller.lib.fast11_init(buf, len(buf)):
        raise ValueError("Weight loading failed")
    a, b = race.roller.evaluate(v, ids, hands)
    return np.column_stack([np.subtract(b[0], a[0]), np.subtract(b[1], a[1])//2])


def evaluate(r, race, n, domain, end):
    v = View.from_state(deal(r["seed"]))
    m = r["opening"]
    ids = [r["base"], m["action"]]
    if deep.choose(v) != ids[0] or race.opening(v) != m:
        raise ValueError("Failed independent policy rescore")
    hands = worlds(v, FAST_N, domain)
    if digest(WEIGHTS) != SMALL_SHA:
        raise ValueError("Wrong small-5")
    small = (C.c_float*27265).from_buffer_copy(WEIGHTS.read_bytes())
    estimates = {}
    for name, buf in (("small5", small), ("e11", race.params)):
        d = fast(race, buf, v, ids, hands)
        estimates[name] = dict(all=d.mean(axis=0).tolist(), matched=d[:n].tolist())
    pairs = [[continuation(hypothetical(v, h), i, end) for i in ids] for h in hands[:n]]
    return dict(seed=r["seed"], ids=ids, eliminated=ids[0] not in m["finalists"],
                outside=ids[1] in m["ids"][6:], estimates=estimates, pairs=pairs)


def analyze(rows, originals, n, domain, end):
    outcome = []
    for r, old in zip(rows, originals, strict=True):
        v = View.from_state(deal(old["seed"]))
        if (r["seed"] != old["seed"] or r["ids"] != [old["base"], old["opening"]["action"]]
                or r["eliminated"] != (old["base"] not in old["opening"]["finalists"])
                or r["outside"] != (old["opening"]["action"] in old["opening"]["ids"][6:])):
            raise ValueError("Changed labels")
        delta = []
        for h, games in zip(worlds(v, n, domain), r["pairs"], strict=True):
            for i, g in zip(r["ids"], games, strict=True):
                if continuation(hypothetical(v, h), i, end, g["steps"]) != g:
                    raise ValueError("Continuation replay failed")
            delta.append([games[1][k] - games[0][k] for k in ("net", "win")])
        obs = dict(deep=np.mean(delta, axis=0))
        for name in ("small5", "e11"):
            fast_data = r["estimates"][name]
            if np.shape(fast_data["matched"]) != (n, 2):
                raise ValueError("Incomplete paired diagnostic")
            obs[name] = np.array(fast_data["all"])
            obs[name+"_minus_deep_same_worlds"] = np.mean(np.subtract(fast_data["matched"], delta), axis=0)
        outcome.append(obs)
    def group(items):
        return {k: {m:metric([row[k][j] for row in items]) for j,m in enumerate(("net","win"))}
                for k in items[0]} if items else {}
    return dict(domain=domain, fast_worlds=FAST_N, deep_worlds=n, openings=len(rows),
                replayed=2*n*len(rows), all=group(outcome),
                eliminated=group([z for z, r in zip(outcome, rows) if r["eliminated"]]),
                survived=group([z for z, r in zip(outcome, rows) if not r["eliminated"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    t, c = monotonic(), process_time()
    end = t + 600
    check(end)
    n, domain = (2, "pilot") if args.pilot else (48, "matched")
    cases = list(disagreements())
    if args.pilot:
        cases = cases[:2]
    path, summary = args.out/"paths.jsonl", args.out/"summary.json"
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
        race = Race()
        with path.open("x") as stream:
            for case in cases:
                record = evaluate(case, race, n, domain, end)
                print(json.dumps(record, separators=(",", ":")), file=stream, flush=True)
                print(case["seed"], round(monotonic()-t, 2), flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    report = analyze(rows, cases, n, domain, end)
    report["sha256"] = digest(path)
    if args.verify:
        if report != json.loads(summary.read_text())["report"]:
            raise ValueError("Audit summary mismatch")
    else:
        summary.write_text(json.dumps(dict(report=report, elapsed_s=monotonic()-t,
                                cpu_s=process_time()-c), indent=2)+"\n")
    print(report["replayed"], "replayed", report["all"]["deep"], flush=True)


if __name__ == "__main__":
    main()
