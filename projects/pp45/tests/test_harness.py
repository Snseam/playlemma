import unittest
from random import Random

from pp45.arena import Player, batches, schedule
from pp45.endings import bomb_case, describe as grade, positions
from pp45.engine import State, deal, parse
from pp45.features import min_leads
from pp45.forecast import _continue, _rollout, estimates
from pp45.metrics import describe, interval
from pp45.player import View, check_answer, prompt_for
from pp45.verify import sensitivity
from pp45.publish import view_game
from pp45.review import explain
from pp45.arena import Game
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory


class HarnessTests(unittest.TestCase):
    def test_move_validation_including_python_bool_trap(self):
        self.assertEqual(check_answer({"actions": [0, 2]}, [1, 3]), [0, 2])
        for malformed in ([0], [0, True], [0, -1], [0, 3], [0, "1"], [0, 1.0]):
            with self.assertRaises(ValueError):
                check_answer({"actions": malformed}, [1, 3])

    def test_blind_prompts_are_unchanged_by_hidden_world(self):
        a = bomb_case()
        b = State((a.hands[0], parse("3")), a.turn, a.target, a.bombs, a.history)
        for version in ("v0", "v1", "v2"):
            self.assertEqual(prompt_for([View.from_state(a)], version),
                             prompt_for([View.from_state(b)], version))
        v = View.from_state(a)
        self.assertEqual(v.bombs, (1, 0))
        note, scores = estimates(v)
        self.assertEqual(note, "报单精算")
        self.assertEqual(max(scores.values()), 145/16)
        self.assertEqual(next(x for a, x in scores.items() if a.kind == "four"), 1)

    def test_same_seed_never_shares_a_context(self):
        players = list(map(Player.parse, ("sol/v0", "sol/v2")))
        games = schedule(players, 151, 4)
        for a, b in zip(games[::2], games[1::2]):
            self.assertEqual(a.start, b.start)
            self.assertEqual(a.players, b.players[::-1])
            # Different game lengths can put the same model on opposite seats.
            b.advance(0, "trial")
        for _, group in batches(games, 3):
            self.assertEqual(len(group), len({g.seed for g in group}))
            self.assertLessEqual(len(group), 3)

    def test_rollout_matches_referee_at_random_prefixes(self):
        rng = Random(191744)
        start = State((parse("55553"), parse("66664")))
        pending = start.play(next(m for m in start.actions() if m.kind == "bomb"))
        # A higher bomb covers the pending bomb, then the 4 wins against the 3.
        self.assertEqual(_rollout(*pending.hands[::-1], pending.target, 1), 11)
        self.assertEqual(_rollout(parse("4"), parse("3"), pending.target, 1), -11)
        for seed in range(100):
            s = deal(seed)
            for _ in range(rng.randrange(15)):
                if s.winner is not None:
                    break
                actions = s.actions()
                s = s.play(next((m for m in actions if m.kind == "bomb"), rng.choice(actions)))
            if s.winner is not None:
                continue
            p = s.turn
            fixed = 10 * (s.bombs[p] - s.bombs[1-p])
            for style in (0, 1):
                x = s
                while x.winner is None:
                    m = _continue(x.hands[x.turn], len(x.hands[1-x.turn]), x.target, style)
                    x = x.play(m)
                self.assertEqual(_rollout(s.hands[p], s.hands[1-p], s.target, style),
                                 x.scores[p] - fixed, (seed, style))
        self.assertEqual(_rollout(parse("5555"), parse("333344446666789"), None, 1), 40)

    def test_min_leads_and_exact_endings(self):
        self.assertEqual(min_leads(parse("3334445")), 1)
        self.assertEqual(min_leads(parse("3456782")), 2)
        corpus = positions(per_group=3)
        self.assertEqual(len({i for i, _, _ in corpus}), 7)
        for case in corpus:
            s = case[2]
            rows = [grade(case, i) for i in range(len(s.actions()))]
            self.assertEqual(min(r["regret"] for r in rows), 0)
            self.assertGreaterEqual(max(r["regret"] for r in rows), .5)

    def test_paired_statistics_use_whole_deals(self):
        rows = []
        for seed, scores in enumerate(((30, -30), (-4, 4), (7, -7))):
            for seat, score in enumerate(scores):
                rows.append(dict(seed=seed, players=["b","a"] if seat else ["a","b"],
                                 scores=[-score,score] if seat else [score,-score],
                                 winner=seat if score > 0 else 1-seat, first=0,
                                 bombs=[0,0], left=["","3"], moves=[]))
        a = describe(rows, "a")
        self.assertEqual((a["ci95"], a["pair_wdl"]), ([0, 0], [0, 3, 0]))
        self.assertEqual(interval([42]), [42,42])
        with self.assertRaises(ValueError):
            describe(rows[:-1], "a")
        rows[0]["left"] = ["", "3"*15]
        self.assertEqual(sensitivity(rows, "a"), {
            "removed_pairs": 1, "games": 4, "net": 0, "mean": 0})

    def test_viewer_uses_archived_values_instead_of_recalculating(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            calls = folder / "calls"
            calls.mkdir()
            g = Game(1300, (Player.parse("luna/v0"), Player.parse("sol/v0")))
            while g.state.winner is None:
                if len(g.state.actions()) == 1:
                    g.advance(0, "forced")
                    continue
                key = str(len(g.steps))
                payload = {"prompt": prompt_for([View.from_state(g.state)], "v0"),
                           "actions": [0]}
                (calls / (key+".json")).write_text(json.dumps(payload))
                g.advance(0, key, 0)
            data = json.loads(json.dumps(g.record()))
            frames = view_game(folder, data)["steps"]
            self.assertTrue(all(len(c) == 1 for s in frames for c in s["cells"]))
            data["scores"][0] += 1
            with self.assertRaises(ValueError):
                view_game(folder, data)

    def test_review_reports_incremental_return(self):
        out = StringIO()
        with redirect_stdout(out):
            explain(bomb_case())
        self.assertIn("+9.0625", out.getvalue())
        self.assertIn("333445566689KKA2", out.getvalue())


if __name__ == "__main__":
    unittest.main()
