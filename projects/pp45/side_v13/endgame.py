"""Finite PP45 public-history continuation game. No policy receives a deal ID."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, prod
import numpy as np
from pp45.engine import DECK, PASS, State, legal, remove, deal
from pp45.player import View


def ranges(history):
    """Rank distribution for a public prefix, conditioning only on legality."""
    pool = remove(DECK, tuple(r for _, m in history for r in m.cards))
    n = [15, 15]
    checks = [[], []]
    target = None
    for i, (p, m) in enumerate(history):
        if i and p == history[i-1][0]:
            raise ValueError('turn')
        checks[p].append((n[1-p], target, m))
        n[p] -= len(m.cards)
        if n[p] <= 0:
            raise ValueError('terminal prefix')
        target = None if m == PASS else m
    if max(n) > 3:
        raise ValueError('small public endings only')

    def possible(p, hand):
        for opp, target, m in reversed(checks[p]):
            hand = tuple(sorted(hand + m.cards))
            if m not in legal(hand, opp, target):
                return False
        return True

    def ways(stock, h):
        return prod(comb(stock[r], k) for r, k in Counter(h).items())

    hands = [[h for h in sorted(set(combinations(pool, n[p]))) if possible(p, h)]
             for p in range(2)]
    for a in hands[0]:
        m = ways(Counter(pool), a)
        rest = Counter(remove(pool, a))
        for b in hands[1]:
            w = m * ways(rest, b)
            if w:
                yield (a, b), w


def prefix(seed):
    from v12.player import choose
    s = deal(seed)
    while s.winner is None:
        v = View.from_state(s)
        if not v.target and len(v.hand) in (2, 3) and v.opp_n in (2, 3):
            return v.history
        s = s.play(v.actions[choose(v)])
    return None


def public_root(history, hands):
    bombs = [0, 0]
    for i, (p, m) in enumerate(history):
        if m == PASS and history[i-1][1].kind == 'bomb':
            bombs[1-p] += 1
    return State(hands, 1-history[-1][0], None if history[-1][1] == PASS else history[-1][1],
                 tuple(bombs), history)


class Sequences:
    """Own action sequences with a single root and perfect recall."""
    def __init__(self):
        self.info = {}
        self.depth = [0]
        self.groups = defaultdict(list)

    def actions(self, v, parent):
        if v not in self.info:
            d = self.depth[parent]+1
            ids = tuple(range(len(self.depth), len(self.depth)+len(v.actions)))
            self.info[v] = parent, ids
            self.depth.extend([d]*len(ids))
            self.groups[d, len(ids)].append((parent, ids))
        prev, ids = self.info[v]
        if prev != parent:
            raise ValueError('imperfect recall')
        return ids

    def finish(self):
        self.layers = [(np.array([p for p, _ in group]), np.array([a for _, a in group]))
                       for _, group in sorted(self.groups.items())]
        self.n = len(self.depth)

    def policy(self, choose):
        x = np.zeros(self.n, dtype=np.int64)
        x[0] = 1
        for v, (parent, ids) in self.info.items():
            x[ids[choose(v)]] = x[parent]
        return x

    def realize(self, regret):
        x = np.ones(self.n)
        for parents, ids in self.layers:
            z = regret[ids]
            z[z.sum(axis=1) == 0] = 1
            x[ids] = x[parents, None]*z/z.sum(axis=1, keepdims=True)
        return x

    def backup(self, u, regret=None):
        """BR if regret omitted, otherwise CFR+ updates using old behavior."""
        u = u.copy()
        br = {}
        for parents, ids in reversed(self.layers):
            q = u[ids]
            if regret is None:
                value = q.max(axis=1)
                for row, choice in zip(ids[:, 0], q.argmax(axis=1)):
                    br[int(row)] = int(choice)
            else:
                r = regret[ids]
                policy = r.copy()
                policy[policy.sum(axis=1)==0] = 1
                value = (q*policy).sum(axis=1)/policy.sum(axis=1)
                regret[ids] = np.maximum(0, r + q - value[:, None])
            np.add.at(u, parents, value)
        return u[0], br


class Game:
    def __init__(self, history):
        self.history = history
        self.players = [Sequences(), Sequences()]
        self.count = self.weight = 0
        leaves = defaultdict(lambda: [0, 0])

        def grow(s, seq, weight):
            while s.winner is None:
                moves = s.actions()
                if len(moves)>1:
                    p = s.turn
                    ids = self.players[p].actions(View.from_state(s), seq[p])
                    for move, i in zip(moves, ids):
                        child = list(seq)
                        child[p] = i
                        grow(s.play(move), tuple(child), weight)
                    return
                s = s.play(moves[0])
            leaves[seq][0] += weight*s.scores[0]
            leaves[seq][1] += weight*(1 if s.winner==0 else -1)

        for hands, w in ranges(history):
            self.weight += w
            self.count += 1
            grow(public_root(history, hands), (0, 0), w)
        if not self.count:
            raise ValueError('no legal hidden hands')
        for player in self.players:
            player.finish()
        self.idx = np.array(list(leaves)).T
        self.values = np.array(list(leaves.values()), dtype=np.int64).T

    def grad(self, p, other, goal):
        a, b = self.idx[p], self.idx[1-p]
        u = self.values[goal] if p==0 else -self.values[goal]
        if np.issubdtype(other.dtype, np.integer):
            out = np.zeros(self.players[p].n, dtype=np.int64)
            np.add.at(out, a, u*other[b])
            return out
        return np.bincount(a, u*other[b], minlength=self.players[p].n)

    def audit(self, x, goal=0):
        # Net points or +/-1. NashConv is the sum of both unilateral gains.
        u = [self.grad(p, x[1-p], goal) for p in (0, 1)]
        best = [self.players[p].backup(u[p])[0] for p in (0, 1)]
        score = u[0] @ x[0]
        gains = [best[0]-score, best[1]+score]
        if min(gains) < -1e-7*self.weight:
            raise ValueError('invalid realization')
        return {'value0':float(score/self.weight), 'br_gain':[float(i/self.weight) for i in gains],
                'bounds': [float(-best[1]/self.weight), float(best[0]/self.weight)],
                'nashconv':float(sum(best)/self.weight)}

    def train(self, goal=0, rounds=128, fixed=None):
        """Alternating regret matching+, linearly averaged realization plans.
        With a fixed opponent profile train both counterstrategies separately.
        """
        regrets = [np.zeros(p.n) for p in self.players]
        policy = [p.realize(r) for p, r in zip(self.players, regrets)]
        avg = [np.zeros_like(r) for r in regrets]
        curve = {}
        for t in range(1, rounds+1):
            for p, player in enumerate(self.players):
                other = (policy if fixed is None else fixed)[1-p]
                player.backup(self.grad(p, other, goal), regrets[p])
                policy[p] = player.realize(regrets[p])
                avg[p] += t*policy[p]
            if t in (1, 8, 32, 128, rounds):
                mean = [a/(t*(t+1)/2) for a in avg]
                if fixed is None:
                    curve[t] = self.audit(mean, goal)
                else:
                    curve[t] = [float(self.grad(p, fixed[1-p], goal) @ (mean[p]-fixed[p])/self.weight)
                                for p in (0, 1)]
        return mean, curve
