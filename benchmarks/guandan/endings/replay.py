"""Read the first changed decision on a frozen trace, without external weights."""
import argparse
import json

from benchmarks.guandan import run
from projects.guandan.game import deal
from research.guandan.certificates import reference
from research.guandan.guard import Guard, correct
from research.guandan.lab import describe, inspect_position

HERE = run.HERE / "endings"


def check_case(record, row):
    state = deal(record["seed"], record["level"])
    for index in row["moves"][:record["step"]-1]:
        state = state.play(index)
    obs = state.observe()
    values, worlds = reference(state)
    played = row["moves"][record["step"]-1]
    chosen = correct(obs, played)
    actor = (obs.seat % 2) ^ row["side"]
    if (worlds != 1 or row["level"] != record["level"] or row["pair"] != record["pair"]
            or record["player"] != row["pair"].split("-")[actor]
            or played != record["proposal"] or chosen != record["selected"]
            or record["secured"] != max(values) or values[chosen] <= values[played]
            or record["original"] != row["net"] * (-1 if actor else 1)):
        raise ValueError("counterfactual does not match the archived deal and independent solver")
    return obs


def cases(data, name=None):
    records = {}
    for item in data["first_changes"]:
        if name and name != item["player"]:
            continue
        pair = item["pair"]
        if pair not in records:
            file = run.HERE / ("tempo" if pair.startswith("V5-") else "frontier") / f"{pair}.jsonl"
            if run.digest(file) != data["inputs"][pair]:
                raise ValueError("trace differs")
            records[pair] = {(r["seed"], r["side"]): r
                             for r in map(json.loads, file.read_text().splitlines())}
        row = records[pair][item["seed"], item["side"]]
        yield item, check_case(item, row)


def rerun(data):
    """Run both complete lines for each changed game, with original policies."""
    from benchmarks.guandan.frontier import match as frontier
    from engines.guandan.tempo import choose
    run.PLAYERS["V5"] = choose
    count = 0
    for item, _ in cases(data):
        pair = item["pair"]
        frontier.setup(pair)
        actor = item["player"]
        args = (item["seed"], item["level"], item["side"])
        original = run.game(pair, *args)
        run.PLAYERS["Guarded"] = Guard(run.PLAYERS[actor])
        corrected = run.game("-".join("Guarded" if p == actor else p for p in pair.split("-")), *args)
        index = item["step"] - 1
        sign = 1 if pair.split("-")[0] == actor else -1
        if (original["moves"][:index] != corrected["moves"][:index]
                or original["moves"][index] != item["proposal"]
                or corrected["moves"][index] != item["selected"]
                or original["net"] * sign != item["original"]
                or corrected["net"] * sign != item["secured"]):
            raise ValueError(f"actual policy replay differs for {pair}, seed {args[0]}")
        count += 1
    print(count, "original and corrected full-game pairs reproduced")


def main():
    data = json.loads((HERE / "guard.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", default="DanLM", choices=sorted({r["player"] for r in data["first_changes"]}))
    parser.add_argument("--case", type=int, default=1)
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--check", action="store_true")
    verification.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if args.rerun:
        rerun(data)
        return
    if args.check:
        print(sum(1 for _ in cases(data)), "explicit game trees checked")
        return
    options = list(cases(data, args.player))
    if not 1 <= args.case <= len(options):
        parser.error(f"--case must be between 1 and {len(options)}")
    entry, obs = options[args.case-1]
    print(f"{entry['pair']} · 种子 {entry['seed']} · 首方座位 {entry['side']+1}、{entry['side']+3}")
    inspect_position(obs)
    print(args.player, "实际选择", describe(obs.moves[entry["proposal"]]), "实际得分", entry["original"])
    print("修正后", describe(obs.moves[entry["selected"]]), "保证得分", entry["secured"])


if __name__ == "__main__":
    main()
