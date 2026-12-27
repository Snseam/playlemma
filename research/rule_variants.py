"""Read-only counterfactuals on development data. No live rules or policies change."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from academy.pp45 import train
from research.pp45.bonus import prepare
from pp45.belief import sample_hands
from pp45.endings import bomb_case
from pp45.engine import State
from pp45.player import View, label

ROOT = Path(__file__).resolve().parents[1]
BONUSES = (0, 1, 2, 3, 5, 9, 10, 11, 20)


def records(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected development data: {path}")
    return map(json.loads, raw.splitlines())


def ending(view, bonus):
    """Net points from now on. Every reply against one card is forced."""
    if view.opp_n != 1 or not 1 <= len(view.hand) <= 8:
        raise ValueError("Expected a PP45 one-card ending")
    possible = sample_hands(view.hand, 1, view.history, view.seat)
    # Exclude prior secured bombs, which add the same constant to every line.
    worlds = [State((view.hand, other), target=view.target) for other in possible]
    if not worlds:
        raise ValueError("No compatible opponent card")

    def total(states, move):
        points, passed = 0, []
        for state in states:
            after = state.play(move)
            if after.winner is None:
                reply, = after.actions()
                after = after.play(reply)
            if after.winner is None:
                passed.append(after)
            else:
                ours, theirs = after.hands
                points += len(theirs) - len(ours) + bonus * (after.bombs[0] - after.bombs[1])
        if passed:
            # One common decision for all indistinguishable worlds after a pass.
            points += max(total(passed, a) for a in passed[0].actions())
        return points

    return tuple(Fraction(total(worlds, move), len(worlds)) for move in view.actions)


def time_switch(policies):
    """One batch = changing one bonus and selecting every move, including all values."""
    times = []
    for bonus in BONUSES * 5:
        start = perf_counter_ns()
        for policy in policies:
            policy.evaluate(bonus)
        times.append(perf_counter_ns() - start)
    return round(median(times) / 1e6, 3)


def pp45():
    bank = train.HERE / "data"
    hashes = json.loads((bank / "manifest.json").read_bytes())["hashes"]
    questions, answers = (records(bank / name, hashes[name])
                          for name in ("questions.jsonl", "answers.jsonl"))
    cases = [(q, a, train.view_from_question(q)) for q, a in zip(questions, answers, strict=True)]
    start = perf_counter_ns()
    policies = [prepare(view) for _, _, view in cases]
    prepare_ms = round((perf_counter_ns() - start) / 1e6, 3)
    counts = Counter()
    for (question, answer, view), policy in zip(cases, policies, strict=True):
        for bonus in BONUSES:
            if policy.evaluate(bonus)[1] != ending(view, bonus):
                raise ValueError(f"PP45 variant mismatch: {question['id']} at {bonus}")
        choice, old = policy.evaluate(10)
        _, new = policy.evaluate(0)
        net = answer["objectives"]["net"]
        if (question["id"] != answer["id"] or question["rules"] != "qsai2_pp45_v1"
                or view.actions != tuple(map(train.read_move, question["actions"]))
                or choice != net["choice"]
                or old != tuple(Fraction(row["expected_net_fraction"]) for row in net["action_values"])):
            raise ValueError(f"PP45 baseline mismatch: {question['id']}")
        top = max(new)
        best = {i for i, value in enumerate(new) if value == top}
        original = set(net["optimal_action_ids"])
        counts["questions"] += 1
        counts["actions"] += len(old)
        counts["values_changed"] += old != new
        counts["best_set_changed"] += original != best
        counts["disjoint"] += original.isdisjoint(best)
    lesson = View.from_state(bomb_case())
    lesson_policy = prepare(lesson)
    example = {}
    for bonus in (1, 2, 10):
        choice, values = lesson_policy.evaluate(bonus)
        example[bonus] = dict(choice=label(lesson.actions[choice]), net=str(values[choice]))
    return dict(counts, bonuses=BONUSES, values_verified=len(BONUSES) * counts["actions"],
                first_lesson=example, prepare_ms=prepare_ms, switch_median_ms=time_switch(policies))


def doudizhu():
    from projects.doudizhu import rules

    folder = ROOT / "benchmarks/doudizhu"
    digest = json.loads((folder / "development.json").read_bytes())["log_sha256"]
    counts = Counter()
    for row in records(folder / "development.jsonl", digest):
        for arm in row["arms"].values():
            state = rules.deal(row["seed"])
            outcome = "unchanged"
            for index in arm["moves"]:
                # Only the old referee may decode the stored index. The variant
                # removes four-with-two-singles if its two kickers form a pair.
                if outcome != "illegal":
                    legal = state.actions()
                    chosen = legal[index]
                    allowed = [m for m in legal if m.kind != "four_two" or len(set(m.cards)) == 3]
                    if chosen not in allowed:
                        outcome = "illegal"
                    elif allowed.index(chosen) != index:
                        outcome = "renumbered"
                    elif len(allowed) != len(legal) and outcome == "unchanged":
                        outcome = "alternatives_only"
                state = state.step(index)
            if (state.winner != arm["winner"] or state.landlord != arm["landlord"]
                    or rules.settle(state)["scores"] != arm["scores"]):
                raise ValueError(f"DDZ baseline mismatch: {row['seed']}")
            counts[outcome] += 1
    return dict(counts, games=sum(counts.values()))


def guandan():
    from projects.guandan import game

    folder = ROOT / "benchmarks/guandan"
    digest = json.loads((folder / "dev.json").read_bytes())["sha256"]
    counts = Counter()
    for row in records(folder / "dev.jsonl", digest):
        if row["level"] != 14:
            continue
        state = game.deal(row["seed"], row["level"])
        for index in row["moves"]:
            state = state.play(index)
        if list(state.order) != row["order"] or state.scores[row["side"]] != row["net"]:
            raise ValueError(f"GD baseline mismatch: {row['seed']}")
        # In these independent A deals both teams start at A.
        strict = state.order[1] == (state.order[0] ^ 2)
        counts["ace_deals"] += 1
        counts["passed"] += state.passed_ace
        counts["strict_passed"] += strict
        counts["end_changed"] += state.passed_ace != strict
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(dict(pp45=pp45(), doudizhu=doudizhu(), guandan=guandan()),
                     ensure_ascii=False, indent=2))
