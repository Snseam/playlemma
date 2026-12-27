"""V7: counterfactual take/pass on V5's first-finisher race. No live State."""
from collections import Counter
from dataclasses import dataclass

from engines.guandan import tempo
from engines.guandan.endgame import unseen
from engines.guandan.search import LeadSearch
from projects.guandan.cards import BOMBS, PASS, legal, power, wild

FEATURES = (
    'base_takes', 'v5_take', 'v5_pass', 'v5_gap', 'our_cards', 'mate_cards',
    'next_cards', 'previous_cards', 'min_opponent', 'leader_cards', 'leader_is_mate',
    'pass_closes', 'previous_is_leader', 'active_size', 'target_size', 'is_bomb', 'target_bomb',
    'active_tier', 'active_rank', 'target_rank', 'rank_increase', 'wild_spent',
    'wild_left', 'jokers_left', 'high_left', 'loners_left', 'same_rank_split',
    'lead_cost_before', 'lead_cost_after', 'lead_cost_saved', 'bombs_before', 'bombs_spent',
    'free_left', 'free_before', 'cards_after', 'last_single_power', 'can_lead_final',
    'enemy_size_match', 'mate_size_match', 'higher_active_ranks', 'higher_target_ranks',
    'recent_mate_passes', 'recent_enemy_passes', 'enemy_bombs_played', 'mate_bombs_played',
    'active_single', 'active_pair', 'unseen_nonwild_cards', 'controls_left', 'active_blocked_length',
)


def candidate(obs, comparison):
    """Never override a finish, a protected partner, a lead, or a certificate."""
    if (obs.order or obs.tribute or obs.resisted or obs.target is None or len(obs.moves) < 2
            or comparison.mode != 'tempo' or obs.moves[0] != PASS):
        return None
    if len(obs.hand) > 16 and min(obs.counts) > 6:
        return None
    # Stable first-index tie-breaking agrees with V5 for positive actions.
    active = max(range(1, len(obs.moves)), key=comparison.values.__getitem__)
    if comparison.best[0] not in (0, active):
        raise ValueError("V5 action outside contrast")
    return active


def features(obs, comparison, active):
    level, seat = obs.level, obs.seat
    mate, nxt, prev = seat ^ 2, (seat+1)%4, (seat-1)%4
    leader = obs.leader
    hand, m, target = obs.hand, obs.moves[active], obs.target
    counts = obs.counts
    heart = wild(level)
    rem = list(hand)
    for c in m.cards:
        rem.remove(c)
    rem = tuple(rem)
    possible = legal(hand, level)
    stock, free = tempo._reserve(hand, possible, level)
    after, free_after = tempo._reserve(rem, legal(rem, level), level)
    own = Counter(c//4 for c in rem if c != heart)
    left = Counter(c//4 for c in unseen(obs) if c != heart)
    if len(hand) <= 12:
        search = LeadSearch(hand, level)
        before_cost, after_cost = search.minimum(hand), search.minimum(rem)
    else:
        before_cost = after_cost = 13
    tier, high = m.strength(level)
    target_tier, target_high = target.strength(level)
    recent = obs.history[-12:]
    def higher(kind, value):
        if kind not in ('single', 'pair', 'triple', 'house'):
            return -1
        need = 1 if kind == 'single' else 2 if kind == 'pair' else 3
        return sum(n >= need and power(r, level) > value for r, n in left.items())

    s, p = comparison.values[active], comparison.values[0]
    x = (
        comparison.best[0] != 0, int(s), int(p), int(s-p), len(hand), counts[mate],
        counts[nxt], counts[prev], min(counts[nxt], counts[prev]), counts[leader], leader == mate,
        leader == nxt, leader == prev, len(m.cards), len(target.cards), tier > 0, target_tier > 0,
        tier, high, target_high, high-target_high, m.cards.count(heart),
        rem.count(heart), sum(c >= 60 for c in rem), sum(power(c//4, level)>=14 for c in rem),
        sum(v == 1 for v in own.values()), sum(own[r] > 0 for r in {c//4 for c in m.cards if c != heart}),
        before_cost, after_cost, before_cost-after_cost, len(stock), len(stock)-len(after),
        len(free_after), len(free), len(rem), power(rem[0]//4, level) if len(rem) == 1 else 0,
        after_cost == 1, len(m.cards) in (counts[nxt], counts[prev]), len(m.cards) == counts[mate],
        higher(m.kind, high), higher(target.kind, target_high),
        sum(a == mate and b == PASS for a,b in recent),
        sum(a in (nxt,prev) and b == PASS for a,b in recent),
        sum(a in (nxt,prev) and b.kind in BOMBS for a,b in obs.history),
        sum(a == mate and b.kind in BOMBS for a,b in obs.history),
        m.kind == 'single', m.kind == 'pair', sum(left.values()),
        sum(power(c//4, level) >= 15 for c in rem),
        min(counts[nxt], counts[prev]) < len(m.cards),
    )
    return tuple(map(int, x))


def predict(model, x):
    value = model['bias']
    for tree in model['trees']:
        node = tree
        while isinstance(node, list):
            j, limit, lo, hi = node
            node = lo if x[j] <= limit else hi
        value += node
    return value


@dataclass(frozen=True, slots=True)
class Player:
    model: dict

    def decide(self, obs):
        comp = tempo.compare(obs)
        base = comp.best[0]
        active = candidate(obs, comp)
        if active is None:
            return base, None
        x = features(obs, comp, active)
        value = predict(self.model, x)
        margin = self.model['margin']
        choice = active if value > margin else 0 if value < -margin else base
        return choice, (base, active, value)

    def __call__(self, obs):
        return self.decide(obs)[0]
