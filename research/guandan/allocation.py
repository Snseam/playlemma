"""Score a hypothetical residual hand using only what its holder has shown.

Features are small integers. Training gets the true allocation as a label.
Inference gets only sampled allocations from the acting player's unseen pool.
"""
from collections import Counter
from dataclasses import dataclass

from projects.guandan.cards import BOMBS, PASS, legal, power, wild


def targets(obs):
    """Target/leader before each play, restricted to the four-live-seat phase."""
    if obs.order or obs.tribute or obs.resisted:
        raise ValueError("requires first-deal four-active history")
    target = leader = None
    for actor, move in obs.history:
        if leader == actor:
            target = leader = None
        yield target, leader
        if move != PASS:
            target, leader = move, actor


@dataclass(frozen=True)
class Context:
    level: int
    shown: tuple
    recent: tuple

    @classmethod
    def from_view(cls, obs, seat):
        shown, recent = [], []
        for (p, m), (target, leader) in zip(obs.history, targets(obs), strict=True):
            if p != seat:
                continue
            if m != PASS:
                shown.append(m)
            recent.append((m, target, leader == (seat ^ 2)))
        return cls(obs.level, tuple(shown), tuple(reversed(recent[-5:])))

    def features(self, hand):
        level, size = self.level, len(hand)
        heart = wild(level)
        ranks = Counter(c//4 for c in hand if c != heart)
        single = [power(r, level) for r, n in ranks.items() if n == 1]
        powers = [power(c//4, level) for c in hand]
        groups = legal(hand, level)
        bombs = {m.cards for m in groups if m.kind in BOMBS}
        longest = max(len(m.cards) for m in groups)
        # A compact description of shape, control and goal proximity.
        result = [
            min(size, 12), int(size == 1), int(size == 2), int(size <= 5),
            hand.count(heart), max(powers), min(powers), sum(powers)//size,
            sum(x >= 15 for x in powers), sum(x >= 16 for x in powers),
            sum(x < 10 for x in powers), len(single), sum(x < 10 for x in single),
            sum(x >= 14 for x in single), sum(n == 2 for n in ranks.values()),
            sum(n == 3 for n in ranks.values()), int(bool(bombs)),
            int(any(m.kind == 'flush' for m in groups)), longest,
            size-longest, int(longest == size), int(longest+1 == size),
            int(any(m.kind == 'straight' for m in groups)),
            int(any(m.kind in ('triples', 'pairs', 'house') for m in groups)),
        ]
        for kind in ('single', 'pair', 'triple', 'house', 'bomb', 'straight'):
            played = [m for m in self.shown if m.kind == kind]
            split = [ranks[m.rank] for m in played]
            result.extend((len(played), sum(split), sum(v > 0 for v in split)))
        # Reconstruct this hypothetical hand backwards. Passing with the
        # ability to go out is especially unlikely. Keep partner passes apart.
        passed = [0] * 6
        overpaid = [0] * 5
        known = list(hand)
        for move, target, partner in self.recent:
            known.extend(move.cards)
            if len(known) > 13:
                break
            moves = legal(tuple(sorted(known)), level, target)
            if any(len(m.cards) == len(known) for m in moves):
                overpaid[0] += 1
            if move == PASS:
                i = 3 * int(partner)
                passed[i] += 1
                passed[i+1] += len(moves) > 1
                passed[i+2] += any(m.kind not in BOMBS for m in moves[1:])
            elif move.kind not in BOMBS:
                overpaid[1] += any(m.kind == move.kind and m.strength(level) < move.strength(level)
                                   for m in moves)
                overpaid[2] += ranks[move.rank] > 0
                overpaid[3] += target is None and len(move.cards) < longest
            elif target:
                overpaid[4] += any(m.kind not in BOMBS for m in moves[1:])
        return tuple(result + passed + overpaid)
