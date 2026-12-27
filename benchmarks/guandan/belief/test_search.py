"""Offline checks. The default project tests have no dependency on model files."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import unittest

from benchmarks.guandan.frontier.external import DanLM
from projects.guandan.game import deal
from engines.guandan.endgame import unseen
from research.guandan import belief
from research.guandan.allocation import Context, targets
from research.guandan.prefix import Prefix
from research.guandan.proposals import propose
from benchmarks.guandan.belief import match
from benchmarks.guandan import run


def positions(row):
    s = deal(row['seed'], row['level'])
    frames = []
    for a in row['moves']:
        frames.append(s)
        s = s.play(a)
    return frames


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DanLM()
        path = Path(__file__).parent/'validation.jsonl'
        cls.games = [positions(json.loads(line)) for line in path.read_text().splitlines()[:13]]

    def test_target_reconstruction(self):
        for game in self.games:
            j = next(i for i, s in enumerate(game) if s.order) - 1
            obs = game[j].observe()
            self.assertEqual(list(targets(obs)), [(s.target, s.leader) for s in game[:j]])
            for p in range(4):
                ctx = Context.from_view(obs, p)
                self.assertEqual(len(ctx.features(game[j].hands[p])), 53)

    def test_public_only(self):
        for game in self.games:
            state = next((s for s in game if belief.eligible(s.observe())), None)
            if not state:
                continue
            obs = state.observe()
            worlds = belief.samples(obs, 12)
            self.assertEqual(sum(worlds.values()), 12)
            for hands in worlds:
                self.assertEqual(tuple(map(len, hands)), obs.counts)
                self.assertEqual(Counter(c for i,h in enumerate(hands) if i!=obs.seat for c in h),
                                 Counter(unseen(obs)))
                self.assertEqual(obs, replace(state, hands=hands).observe())
            swap = replace(state, hands=next(iter(worlds))).observe()
            self.assertEqual(worlds, belief.samples(swap, 12))
            self.assertEqual(belief.prior(obs, worlds).tolist(), belief.prior(swap, worlds).tolist())

    def test_swapped_private_hands_cannot_affect_choice(self):
        for game in self.games:
            for state in game:
                obs = state.observe()
                if not belief.eligible(obs):
                    continue
                q = self.model.forward(*self.model.inputs(obs))
                if len(belief.options(obs, q)) < 2 or abs(q.max()) > 2.6:
                    continue
                hands = next(h for h in belief.samples(obs, 30) if h != state.hands)
                other = replace(state, hands=hands).observe()
                first = belief.decision(self.model, obs, q)
                self.assertIsNotNone(first[1])
                self.assertEqual(first[0], belief.Player(self.model)(other))
                return
        self.fail('no search intervention candidate checked')

    def test_proposals(self):
        tested = 0
        for game in self.games[:6]:
            for state in game:
                obs = state.observe()
                if not belief.eligible(obs):
                    continue
                worlds = propose(obs, 32, 0)
                self.assertEqual(list(worlds), list(belief.samples(obs, 32)))
                self.model.np.testing.assert_allclose(
                    belief.prior(obs, worlds), list(worlds.values()), atol=2e-5)
                for hands in propose(obs, 16, 32):
                    self.assertEqual(obs, replace(state, hands=hands).observe())
                    self.assertEqual(Counter(c for hand in state.hands for c in hand),
                                     Counter(c for hand in hands for c in hand))
                tested += 1
                break
        self.assertGreaterEqual(tested, 2)

    def test_pair_cache_transparency(self):
        outputs = []
        # Two assignments of a development deal have identical early histories.
        for cached in (False, True):
            events, predict = match.initialize("V6-DanLM", cached)
            results = []
            for side in (0, 1):
                row = run.game("V6-DanLM", 85100103, 13, side)
                results.append((row['moves'], row['net'], events.copy()))
                events.clear()
            self.assertEqual(bool(predict.cache_info().hits), cached)
            outputs.append(results)
        self.assertEqual(*outputs)

    def test_context(self):
        base = self.model
        np = base.np
        observed = 0
        worst = 0
        with base.torch.inference_mode():
            for game in self.games[:6]:
                i = next(j for j,s in enumerate(game) if s.order) - 5
                prefix = Prefix(base, game[i].observe())
                # The marker of the hand about to be played must have no access
                # to the later action, including public cards played since then.
                for j in range(i-5, i):
                    obs = game[j].observe()
                    q = prefix.scores(prefix.vectors[obs.seat], [prefix.pos[j]],
                                      [(obs.hand, obs.moves)])[0]
                    ref = base.forward(*base.inputs(obs))
                    worst = max(worst, float(np.max(abs(q-ref))))
                    self.assertEqual(int(q.argmax()), int(ref.argmax()))
                    observed += 1
                states = game[i:i+10]
                future = [replace(s, history=s.history[i:]).observe() for s in states]
                for q, s in zip(prefix.predict(future), states, strict=True):
                    ref = base.forward(*base.inputs(s.observe()))
                    worst = max(worst, float(np.max(abs(q-ref))))
                    self.assertEqual(int(q.argmax()), int(ref.argmax()))
                    observed += 1
        self.assertGreaterEqual(observed, 80)
        self.assertLess(worst, 1e-4)
        print('past/future checks', observed, 'max |Q error|', worst)


if __name__ == '__main__':
    unittest.main()
