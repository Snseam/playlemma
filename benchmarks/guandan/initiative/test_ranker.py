"""Public observation isolation, exact training labels and frozen replay integrity."""
from dataclasses import replace
import json
from random import Random
import unittest

from engines.guandan import tempo
from engines.guandan.endgame import unseen
from projects.guandan.game import deal
from research.guandan.initiative import FEATURES, Player, candidate, features
from .collect import HERE, SPLITS, deals, finish
from .match import verify


class TestInitiative(unittest.TestCase):
    def test_disjoint(self):
        seen = set()
        for split in SPLITS:
            group = {s for s, _ in deals(split)}
            self.assertFalse(group & seen)
            seen |= group

    def test_paired_labels(self):
        with (HERE/'smoke.jsonl').open() as cases:
            for line in cases:
                row = json.loads(line)
                steps = {f['step']:f for f in row['frames']}
                s = deal(row['seed'], row['level'])
                while s.turn is not None:
                    o = s.observe()
                    if len(s.history) in steps:
                        f = steps.pop(len(s.history))
                        self.assertFalse(o.order)
                        c = tempo.compare(o)
                        i = candidate(o, c)
                        self.assertEqual(i, f['active'])
                        self.assertEqual(c.best[0], f['original'])
                        self.assertEqual(f['x'], list(features(o, c, i)))
                        self.assertEqual(f['take'], finish(s.play(i)).scores[o.seat])
                        self.assertEqual(f['give'], finish(s.play(0)).scores[o.seat])
                    s = s.play(tempo.choose(o))
                self.assertFalse(steps)

    def test_private_permutation(self):
        player = Player(verify())
        rng = Random(10)
        tested = 0
        for seed, level in list(deals('smoke'))[:3]:
            state = deal(seed, level)
            while state.turn is not None:
                obs = state.observe()
                action, log = player.decide(obs)
                if log is not None:
                    pool = list(unseen(obs))
                    rng.shuffle(pool)
                    hands = list(state.hands)
                    pos = 0
                    for i, n in enumerate(obs.counts):
                        if i != obs.seat:
                            hands[i] = tuple(sorted(pool[pos:pos+n]))
                            pos += n
                    clone = replace(state, hands=tuple(hands))
                    self.assertEqual(obs, clone.observe())
                    self.assertEqual((action, log), player.decide(clone.observe()))
                    tested += state.hands != clone.hands
                    self.assertIn(action, (0,log[1]))
                else:
                    self.assertEqual(action, tempo.choose(obs))
                state = state.play(action)
        self.assertGreater(tested, 20)

    def test_only_before_head_and_only_when_following(self):
        player = Player(verify())
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        for seed, level in list(deals('smoke'))[:3]:
            state = deal(seed, level)
            while state.turn is not None:
                obs = state.observe()
                action, record = player.decide(obs)
                if obs.order or obs.target is None or any(len(m.cards)==len(obs.hand) for m in obs.moves):
                    self.assertIsNone(record)
                    self.assertEqual(action, tempo.choose(obs))
                state = state.play(action)


if __name__ == '__main__':
    unittest.main()
