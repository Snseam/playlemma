"""Public posterior, exact endgame and deployment-policy regression tests."""
from collections import Counter
import json
from pathlib import Path
import unittest

from adapters import doudizhu as game
from engines.doudizhu import compact, proof, worlds
from projects.doudizhu.rules import cards, deal
from research.doudizhu.guarantees import SOURCE

HERE = Path(__file__).resolve().parent


def archived():
    with SOURCE.open() as records:
        matches = {(r["seed"], r["seat"]): r for r in map(json.loads, records)}
    with (HERE / "guarantees.jsonl").open() as f:
        for q in map(json.loads, f):
            row = matches[q["seed"], q["rotation"]]
            s = deal(q["seed"])
            for i in row["arms"]["v2"]["moves"][:q["step"]]:
                s = s.step(i)
            yield q, s


class CheckEndgame(unittest.TestCase):
    def test_all_short_positions(self):
        totals = Counter()
        for q, s in archived():
            actor = s.actor()
            report = game.analyze(s, "win")
            self.assertEqual(report["choice"], game.choose(s, "standard"))
            self.assertEqual(report["proof"]["lower"], q["lower"])
            self.assertEqual(report["proof"]["upper"], q["upper"])
            self.assertEqual(report["best_indices"], q["optimal_indices"])
            self.assertTrue(report["exact"])
            for i, row in enumerate(report["actions"]):
                self.assertEqual(row["value"], q["actions"][i]["lower"] / q["mass"])
            alt, _ = worlds.worlds(actor)
            for possible in alt.values():
                self.assertEqual(possible.actor(), actor)
                self.assertEqual(game.view(possible, actor.seat), game.view(s, actor.seat))
            totals.update(cases=1, actions=len(actor.actions), worlds=len(alt), forced=int(q["guaranteed"]))
        self.assertEqual(totals, {"cases": 139, "actions": 407, "worlds": 669, "forced": 70})

    def test_ambiguous_landlord_hand(self):
        _, s = next((q, s) for q, s in archived() if q["seed"] == 93000015)
        self.assertEqual(cards(s.actor().hand), ["10", "J", "大王"])
        self.assertEqual(cards(proof.position(s.actor()).pool), ["6", "J", "Q", "K", "A"])
        report = game.analyze(s, "win")
        self.assertEqual([a["value"] for a in report["actions"]], [0.2, 0.4, 0])
        self.assertEqual(report["choice"], 1)
        self.assertEqual(report["proof"]["guaranteed_indices"], [])
        self.assertEqual(compact.choose(s.actor()), 0)

    def test_budget_never_becomes_a_proof(self):
        _, s = next((q, s) for q, s in archived() if q["guaranteed"])
        cut = proof.solve(s.actor(), 0)
        self.assertFalse(cut.complete)
        self.assertFalse(cut.winners)
        self.assertTrue(proof.solve(s.actor(), None).winners)

    def test_known_bottom_not_assigned_to_teammate(self):
        cases = 0
        for _, s in archived():
            v = s.actor()
            reserved = proof.position(v).reserved
            if not reserved:
                continue
            cases += 1
            for alternative in worlds.worlds(v)[0].values():
                self.assertTrue(Counter(reserved) <= Counter(alternative.hands[s.landlord]))
        self.assertGreater(cases, 0)


if __name__ == "__main__":
    unittest.main()
