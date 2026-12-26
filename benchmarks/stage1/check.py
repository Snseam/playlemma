"""Check every exported academy answer against the public player and frozen oracle."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from academy.pp45.train import load_jsonl, view_from_question
from arena.pp45_match import GOALS
from engines.pp45 import solve
from pp45.belief import sample_hands
from pp45.engine import show
from pp45.oracle import one_card_values

BANK = ROOT / "academy/pp45/data"


def require(check, context):
    if not check:
        raise ValueError(context)


def check_one(q, answer):
    qid = q["id"]
    require(answer["id"] == qid and set(answer["objectives"]) == set(GOALS), qid)
    v = view_from_question(q)
    possible = sample_hands(v.hand, v.opp_n, v.history, v.seat)
    require(show(tuple(h[0] for h in possible)) == answer["compatible_cards"], (qid, "belief"))
    ref = one_card_values(v.hand, possible, v.target)
    solutions = {}
    for goal in GOALS:
        saved = answer["objectives"][goal]
        result = solve(v, goal)
        require(result.exact and result.worlds == len(possible) == answer["world_count"], (qid, goal))
        require(len(result.actions) == len(v.actions) == len(q["actions"]), (qid, goal, "coverage"))
        require(list(result.best_indices) == saved["optimal_action_ids"] and
                result.choice == saved["choice"], (qid, goal, "ties"))
        best = result.actions[result.choice].utility
        require(best == Fraction(saved["best_fraction"]), (qid, goal, "best"))
        for i, (a, x) in enumerate(zip(result.actions, saved["action_values"], strict=True)):
            require(a.index == i == x["id"] and a.move == v.actions[i] and
                    a.net == Fraction(x["expected_net_fraction"]) and
                    a.win == Fraction(x["win_probability_fraction"]) and
                    a.utility == Fraction(x["fraction"]) and
                    best - a.utility == Fraction(x["regret_fraction"]), (qid, goal, i))
            if goal == "net":
                require(float(a.net) == ref[a.move], (qid, i, "archive"))
        solutions[goal] = result
    return solutions


def compare():
    questions = load_jsonl(BANK / "questions.jsonl")
    answers = load_jsonl(BANK / "answers.jsonl")
    require(len(questions) == len({q["id"] for q in questions}) == 100, "unique questions")
    stats = Counter()
    for q, a in zip(questions, answers, strict=True):
        solutions = check_one(q, a)
        stats["questions"] += 1
        stats["legal_actions"] += len(q["actions"])
        stats["objective_values"] += len(q["actions"]) * len(GOALS)
        stats["tie_in_any_goal"] += any(len(r.best_indices) > 1 for r in solutions.values())
        stats["different_optimal_sets"] += len({r.best_indices for r in solutions.values()}) > 1
        for x, y in combinations(GOALS, 2):
            u, v = solutions[x], solutions[y]
            stats[x+"_"+y+"_different_choice"] += u.choice != v.choice
            stats[x+"_"+y+"_disjoint"] += set(u.best_indices).isdisjoint(v.best_indices)
    return dict(stats)


if __name__ == "__main__":
    result = compare()
    print(json.dumps(result, indent=2, sort_keys=True))
    if "--export" not in sys.argv:
        require(result == json.loads((HERE / "crosscheck.json").read_bytes()), "summary")
