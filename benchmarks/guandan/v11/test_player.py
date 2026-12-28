"""Integrity, determinism, hidden-card invariance, and isolation tests for GD108 V11."""
from dataclasses import replace
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from engines.guandan.endgame import unseen
from projects.guandan.cards import PASS
from projects.guandan.game import State, deal
from research.guandan.v11.engine import Player as V11

ROOT = Path(__file__).resolve().parents[3]


class V11PlayerTests(unittest.TestCase):
    def test_determinism_legality_and_hidden_invariance(self):
        player = V11()
        rng = Random(110011)
        checked = 0
        for level in range(2, 15):
            state = deal(11900000 + level, level)
            while state.turn is not None:
                obs = state.observe()
                choice = player(obs)
                self.assertIn(choice, range(len(obs.moves)))
                # Exact determinism
                self.assertEqual(player(obs), choice)
                # Hidden-card reshuffle invariance: observation unchanged -> identical move
                if len(obs.moves) > 1 and len(obs.order) < 2 and rng.random() < 0.25:
                    pool = list(unseen(obs))
                    rng.shuffle(pool)
                    hands, pos = [], 0
                    for s, cnt in enumerate(obs.counts):
                        if s == obs.seat:
                            hands.append(obs.hand)
                        else:
                            hands.append(tuple(sorted(pool[pos : pos + cnt])))
                            pos += cnt
                    alt = State(
                        tuple(hands), obs.seat, obs.level, (obs.level, obs.level),
                        obs.target, obs.leader, state.passes, obs.order, obs.history,
                    )
                    self.assertEqual(alt.observe(), obs)
                    self.assertEqual(player(alt.observe()), choice)
                    checked += 1
                state = state.play(choice)
        self.assertGreater(checked, 80)

    def test_minimal_isolated_runtime_without_numpy_or_torch(self):
        import json
        manifest = json.loads((ROOT / "deploy/gd_inference.json").read_text())
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for rel in (*manifest.keys(), "projects/guandan/cards.py", "projects/guandan/game.py"):
                p = dst / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, p)
            script = (
                f"import sys; sys.path.insert(0, {str(dst)!r}); "
                "sys.modules['numpy']=None; sys.modules['torch']=None; "
                "from projects.guandan.game import deal; "
                "from research.guandan.v11.engine import Player; "
                "pl=Player(); st=deal(11990001, 7); steps=0\n"
                "while st.turn is not None:\n"
                "    st=st.play(pl(st.observe())); steps+=1\n"
                "assert steps > 20 and len(st.order)==4, (steps, st.order)\n"
                "print('ISOLATED_OK', steps, st.order, st.scores)\n"
            )
            res = subprocess.run(
                [sys.executable, "-I", "-B", "-c", script],
                cwd=dst, env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin"},
                capture_output=True, text=True, check=True,
            )
            self.assertIn("ISOLATED_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
