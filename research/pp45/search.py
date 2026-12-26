"""Construct candidate equilibria. Only regeneration needs NumPy."""
from collections import defaultdict
from fractions import Fraction as F

import numpy as np

from pp45.player import View
from side_v13.endgame import Game, Sequences


class Search(Game):
    """Feed physical deals or a conditioned range to the archived CFR+ trainer."""
    def __init__(self, roots):
        self.players = [Sequences(), Sequences()]
        self.weight = sum(roots.values())
        leaves = defaultdict(lambda: [0, 0])

        def walk(s, seq, mass):
            if s.winner is not None:
                leaves[seq][0] += mass * s.scores[0]
                leaves[seq][1] += mass * (1 if s.winner == 0 else -1)
                return
            p = s.turn
            moves = s.actions()
            if len(moves) == 1:
                walk(s.play(moves[0]), seq, mass)
                return
            ids = self.players[p].actions(View.from_state(s), seq[p])
            for move, child in zip(moves, ids):
                new = list(seq)
                new[p] = child
                walk(s.play(move), tuple(new), mass)

        for root, mass in roots.items():
            walk(root, (0, 0), mass)
        for player in self.players:
            player.finish()
        self.idx = np.array(list(leaves)).T
        self.values = np.array(list(leaves.values()), dtype=np.int64).T

    def rational(self, plans, max_den):
        policy = {}
        for player, plan in zip(self.players, plans):
            for view, (parent, ids) in player.info.items():
                if plan[parent] > 0:
                    row = [F(float(plan[i] / plan[parent])).limit_denominator(max_den)
                           for i in ids]
                else:
                    row = [F(1)] * len(ids)
                if not sum(row):
                    row = [F(1)] * len(ids)
                policy[view] = tuple(p / sum(row) for p in row)
        return policy


def train(roots, goal):
    search = Search(roots)
    plans, _ = search.train(int(goal == 'win'), rounds=256)
    return search.rational(plans, max_den=32)
