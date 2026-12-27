"""Recompute physical-card priors, public one-card threats and held-out lesson positions."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb
from pathlib import Path

from adapters import doudizhu
from projects.doudizhu.rules import DECK, View, cards, deal, legal

HERE = Path(__file__).resolve().parent


def opening():
    deals = comb(54, 17)
    return {
        "unseen_allocations_before_bids": comb(37, 3) * comb(34, 17),
        "unknown_hands_after_becoming_landlord": comb(34, 17),
        "joker_pair_probability_in_original_hand": str(Fraction(comb(52, 15), deals)),
        "expected_bombs_in_original_hand": str(Fraction(13 * comb(50, 13), deals)),
        "both_jokers_in_bottom_if_neither_held": str(Fraction(35, comb(37, 3))),
        "other_joker_in_bottom_if_one_held": str(Fraction(comb(36, 2), comb(37, 3))),
    }


def public_risk(view: View):
    """Enumerate 11 equally weighted physical cards. No opponent policy inference."""
    if view.landlord != view.seat or view.counts[1:] != (1, 10) or view.seat != 0:
        raise ValueError("expected landlord at seat zero, one card downstream")
    remainder = Counter(DECK)
    remainder.subtract(view.hand)
    for _, m in view.history:
        remainder.subtract(m.cards)
    pool = list(remainder.elements())
    if len(pool) != 11 or min(remainder.values()) < 0:
        raise ValueError("inconsistent public history")
    risks = {}
    for m in view.actions:
        if not m.cards:
            continue
        labels = " ".join(cards(m.cards))
        immediate, interrupt = 0, 0
        for i, r in enumerate(pool):
            one = len(legal((r,), m)) > 1
            ten = len(legal(tuple(pool[:i] + pool[i + 1:]), m)) > 1
            immediate += one
            interrupt += one or ten
        risks[labels] = {"next_can_exit": str(Fraction(immediate, len(pool))),
                         "someone_can_cover": str(Fraction(interrupt, len(pool)))}
    return {"hand": cards(view.hand), "unseen": cards(tuple(pool)), "branches": risks}


def review(seed, step):
    path = HERE.parents[1] / "benchmarks" / "doudizhu" / "acceptance.jsonl"
    with path.open() as log:
        row = next(r for r in map(json.loads, log) if r["seed"] == seed and r["seat"] == 0)
    arms = row["arms"]
    prefix = arms["v2"]["moves"][:step]
    if prefix != arms["v1"]["moves"][:step]:
        raise ValueError("not a shared decision")
    s = deal(seed)
    for index in prefix:
        s = s.step(index)
    facts = public_risk(s.actor())
    facts["step"] = step
    facts["observed"] = {}
    for key in ("v1", "v2"):
        branch = arms[key]
        index = branch["moves"][step]
        end = s
        for i in branch["moves"][step:]:
            end = end.step(i)
        scores = doudizhu.result(end)["scores"]
        if scores != branch["scores"]:
            raise ValueError("replay disagreement")
        facts["observed"][key] = {"action": doudizhu.actions(s)[index]["label"], "scores": scores}
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = {"opening": opening(), "93000024": review(93000024, 42), "93000054": review(93000054, 45)}
    if (report["93000024"]["branches"]["小王"]["someone_can_cover"] != "0"
            or report["93000054"]["branches"]["小王 大王"]["someone_can_cover"] != "0"
            or report["93000054"]["branches"]["K"]["next_can_exit"] != "3/11"):
        raise ValueError("lesson evidence changed")
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    path = HERE / "results.json"
    if args.write:
        path.write_text(output)
    elif path.read_text() != output:
        raise ValueError("research artifact changed")
    print(output)


if __name__ == "__main__":
    main()
