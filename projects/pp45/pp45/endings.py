"""Held-out one-card decisions. Offline verification by default, Codex only with --run."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import fmean
from types import SimpleNamespace

from .arena import Player, query, save
from .audit import _read, _require, _same, _validate_call
from .belief import sample_hands
from .engine import State, deal, parse, show
from .oracle import one_card_values
from .player import View, label, prompt_for


def bomb_case():
    """A reachable seven-card decision where finishing immediately forgoes points."""
    s = State((parse("TTTTQQQQ7777345"), parse("888999456KJJJJA")), turn=1)
    for text in ("888999456K", "TTTT", "JJJJ", "QQQQ", ""):
        (action,) = [m for m in s.actions() if m.cards == parse(text)]
        s = s.play(action)
    return s


def values_for(s):
    view = View.from_state(s)
    possible = sample_hands(view.hand, 1, view.history, view.seat)
    return possible, one_card_values(view.hand, possible, view.target)


def positions(per_group=16):
    """One position per fresh random deal, balanced for an immediate legal finish."""
    seeds = {True: 0, False: 0}
    cases = []
    for seed in range(80001, 90001):
        s = deal(seed)
        rng = Random(290000 + seed)
        while s.winner is None:
            us, them = s.hands[s.turn], s.hands[1-s.turn]
            moves = s.actions()
            if len(them) == 1 and 2 <= len(us) <= 8 and len(moves) >= 2:
                finish = any(a.cards == us for a in moves)
                if seeds[finish] < per_group:
                    possible, scores = values_for(s)
                    if (len(set(possible)) >= 2
                            and max(scores.values()) - min(scores.values()) >= .5):
                        seeds[finish] += 1
                        cases.append((str(seed), "can_finish" if finish else "continue", s))
                        break
            s = s.play(rng.choice(moves))
        if min(seeds.values()) == per_group:
            return cases + [("bomb", "constructed", bomb_case())]
    raise ValueError("Insufficient eligible endings")


def describe(case, choice):
    tag, group, s = case
    possible, scores = values_for(s)
    best = max(scores.values())
    action = s.actions()[choice]
    return dict(id=tag, group=group, hand=show(s.hands[s.turn]),
                candidate_cards=show(tuple(h[0] for h in possible)),
                best=[label(m) for m, v in scores.items() if v == best],
                chosen=label(action), ev=scores[action], optimal_ev=best,
                regret=best - scores[action])


def evaluate(root: Path, run=False):
    cases = positions()
    players = [Player.parse("sol/" + version) for version in ("v0", "v1", "v2")]
    jobs = [(p, cases[i:i+11]) for p in players for i in range(0, len(cases), 11)]
    if run:
        (root / "calls").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(query, p, [SimpleNamespace(state=s) for _, _, s in group], root, 2)
                     for p, group in jobs]
            for task in tasks:
                task.result()
    rows = {str(p): [] for p in players}
    usage = Counter()
    keys, threads = set(), set()
    for p, group in jobs:
        views = [View.from_state(s) for _, _, s in group]
        prompt = prompt_for(views, p.version)
        key = sha256(f"{p.model} {p.effort}\n{prompt}".encode()).hexdigest()
        record = _read(root / "calls" / f"{key}.json")
        choices = _validate_call(record, key, p, views, fast=False)
        _require(record["thread"] not in threads, "Thread reuse")
        keys.add(key)
        threads.add(record["thread"])
        usage.update(record["usage"])
        usage.update(calls=1, retries=len(record["errors"]))
        for i, (case, choice) in enumerate(zip(group, choices, strict=True)):
            rows[str(p)].append(dict(**describe(case, choice), source=key, row=i))
    _require(keys == {f.stem for f in (root / "calls").glob("*.json")}, "Unreferenced call")
    summary = {}
    for player, decisions in rows.items():
        data = [r for r in decisions if r["group"] != "constructed"]
        summary[player] = dict(n=len(data), optimal=sum(r["regret"] == 0 for r in data),
                               mean_regret=round(fmean(r["regret"] for r in data), 5),
                               bomb=decisions[-1]["chosen"], bomb_regret=decisions[-1]["regret"])
    for file, obj in (("answers", rows), ("summary", dict(summary=summary, recorded_usage=dict(usage)))):
        path = root / f"{file}.json"
        if run:
            save(path, obj)
        _require(_same(_read(path), obj), f"Recomputed {file} differs")
    return summary


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--run", action="store_true", help="Run any uncached Codex decisions")
    args = ap.parse_args()
    for p, report in evaluate(args.directory, args.run).items():
        print(p, report)


if __name__ == "__main__":
    main()
