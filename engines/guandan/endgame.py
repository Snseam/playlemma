"""Public-information certificates for GD108-v1, with no access to a live State."""
from collections import Counter
from dataclasses import dataclass
from itertools import takewhile

from projects.guandan.cards import DECK, PASS, legal
from projects.guandan.game import Observation, State


@dataclass(frozen=True, slots=True)
class Certificate:
    # Scores at the root player's seat. Equal scores may have many witnesses.
    values: tuple[int, ...]
    nodes: int
    proof: str

    @property
    def best(self):
        value = max(self.values)
        return tuple(i for i, v in enumerate(self.values) if v == value)


def unseen(obs):
    counts = Counter(DECK)
    counts.subtract(obs.hand)
    for _, move in obs.history:
        counts.subtract(move.cards)
    if (min(counts.values()) < 0 or counts.total() != sum(obs.counts) - len(obs.hand)
            or len(obs.hand) != obs.counts[obs.seat]):
        raise ValueError("需要完整、合法的公开牌史")
    return tuple(counts.elements())


class _Limit(Exception):
    pass


def solve(obs: Observation, *, max_cards=14, max_nodes=6000) -> Certificate | None:
    """Solve every root action, or return no certificate at all on budget expiry."""
    if len(obs.order) != 2:
        return None
    seat = obs.seat
    own_head = obs.order[0] % 2 == seat % 2
    if obs.order[0] % 2 == obs.order[1] % 2:
        return Certificate((-3,) * len(obs.moves), 0, "对方已包揽前两名，所有出法同为 −3 级分。")
    if sum(obs.counts) > max_cards:
        return None
    last = next(i for i, n in enumerate(obs.counts) if i != seat and n)
    hands = [()] * 4
    hands[seat] = obs.hand
    hands[last] = unseen(obs)
    passes = 0
    if obs.target:
        passes = sum(1 for _ in takewhile(lambda row: row[1] == PASS, reversed(obs.history)))
    root = State(tuple(hands), seat, obs.level, target=obs.target, leader=obs.leader,
                 passes=passes, order=obs.order)
    if root.actions() != obs.moves:
        raise ValueError("动作表与公开局面不一致")

    # Third place decides the only uncertainty. At every interior node the
    # actor needs ONE continuation forcing their own third place (AND/OR).
    memo = {}
    nodes = 0

    def third(s):
        nonlocal nodes
        if s.turn is None:
            return s.order[2]
        key = (s.hands, s.turn, s.target, s.leader, s.passes)
        if key in memo:
            return memo[key]
        nodes += 1
        if nodes > max_nodes:
            raise _Limit
        moves = s.actions()
        length = len(s.hands[s.turn])
        if any(len(m.cards) == length for m in moves):
            memo[key] = s.turn
            return s.turn
        for i in sorted(range(len(moves)), key=lambda j: -len(moves[j].cards)):
            winner = third(s.play(i))
            if winner == s.turn:
                break
        memo[key] = winner
        return winner

    try:
        results = [third(root.play(i)) == seat for i in range(len(obs.moves))]
    except _Limit:
        return None
    # If own partner was first, third vs fourth is +2 vs +1.
    # If own partner was second, third vs fourth is -1 vs -2.
    base = 1 if own_head else -2
    return Certificate(tuple(base + win for win in results), nodes,
                       "仅两人有牌，全部余牌由两副牌扣除公开出牌与本人手牌确定。"
                       "逐一比较所有首着，双方均按最有利的后续出法争三游。")


def guaranteed(obs: Observation) -> tuple[int, ...]:
    """Certified next finisher via an unanswerable lead and a final group.

    All outstanding cards are merged into one conservative pool. This test
    assumes no distribution and does not need the teammate to cooperate.
    """
    if len(obs.hand) > 10 or len(obs.order) >= 2:
        return ()
    finishes = tuple(i for i, m in enumerate(obs.moves) if len(m.cards) == len(obs.hand))
    if finishes:
        return finishes
    most = max(n for s, n in enumerate(obs.counts) if s != obs.seat)
    if most > 12 or sum(obs.counts) - len(obs.hand) > 20:
        return ()
    leads = {m.cards for m in legal(obs.hand, obs.level)}
    pool = unseen(obs)
    answer = []
    for i, m in enumerate(obs.moves):
        if m == PASS:
            continue
        left = list(obs.hand)
        for c in m.cards:
            left.remove(c)
        if tuple(left) not in leads:
            continue
        if not any(len(reply.cards) <= most for reply in legal(pool, obs.level, m)[1:]):
            answer.append(i)
    return tuple(answer)


def security(obs: Observation, *, max_cards=10, max_nodes=3500) -> Certificate | None:
    """Pure worst-case guarantee after partner wins first, before any other exit.

    An unknown opponent allocation is chosen adversarially, not uniformly.
    With no tribute every history of legal opponent moves taken from the union
    is realizable by a fixed deal: assign to each seat its actual played cards
    on that path, then distribute leftovers by final counts. A pass is optional.
    Our actions depend on the pool and public history, never the split.
    """
    if (obs.order != (obs.seat ^ 2,) or obs.tribute or obs.resisted
            or sum(obs.counts) > max_cards):
        return None
    seat = obs.seat
    enemies = (seat ^ 1, seat ^ 3)
    pool = unseen(obs)
    passes = 0
    if obs.target:
        passes = sum(1 for _ in takewhile(lambda row: row[1] == PASS, reversed(obs.history)))
    memo = {}
    nodes = 0

    def branch(hand, hidden, counts, turn, target, leader, passed, order, move):
        # Construct a representative allocation that can make this one move.
        # It is discarded immediately afterwards; the policy never sees it.
        hands = [()] * 4
        hands[seat] = hand
        actor = turn if turn != seat else enemies[0]
        other = actor ^ 2
        from_pool = move.cards if turn != seat else ()
        left = list(hidden)
        for c in from_pool:
            left.remove(c)
        fill = counts[actor] - len(from_pool)
        hands[actor] = tuple(sorted(from_pool + tuple(left[:fill])))
        hands[other] = tuple(left[fill:])
        state = State(tuple(hands), turn, obs.level, target=target, leader=leader,
                      passes=passed, order=order)
        state = state.play(state.actions().index(move))
        if not state.hands[seat]:
            return 4 - state.order.index(seat)
        if state.turn is None:
            return state.scores[seat]
        key = (state.hands[seat], tuple(left), tuple(map(len, state.hands)), state.turn,
               state.target, state.leader, state.passes, state.order)
        return value(key)

    def value(key):
        nonlocal nodes
        if key in memo:
            return memo[key]
        nodes += 1
        if nodes > max_nodes:
            raise _Limit
        hand, hidden, counts, turn, target, _, _, order = key
        mine = turn == seat
        choices = legal(hand if mine else hidden, obs.level, target)
        best = 0 if mine else 4
        for move in sorted(choices, key=lambda m: -len(m.cards)):
            if len(move.cards) > counts[turn]:
                continue
            score = branch(*key, move)
            best = max(best, score) if mine else min(best, score)
            if (mine and best == 4 - len(order)) or (not mine and best == 1):
                break
        memo[key] = best
        return best

    root = (obs.hand, pool, obs.counts, seat, obs.target, obs.leader, passes, obs.order)
    try:
        values = tuple(branch(*root, move) for move in obs.moves)
    except _Limit:
        return None
    return Certificate(values, nodes,
                       "对家已拿头游。枚举与公开出牌相容的对手出法，按最不利分牌和应对求可保证的级分。"
                       "这一结果限于无贡牌、确定性策略的保底目标。")
