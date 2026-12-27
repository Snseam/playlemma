"""V5. Non-overlapping reserves, initiative and public endgame certificates."""
from collections import Counter

from projects.guandan.cards import BOMBS, PASS, legal, power, wild
from projects.guandan.game import Observation
from .endgame import security, solve
from .structure import Comparison


def _reserve(hand, moves, level):
    """Greedy packing, with physical multiplicities for duplicate faces.

    Use the fewest wilds first, then stronger tiers. For an equal tier prefer
    faces from short ranks, so taking a flush tends to preserve other groups.
    """
    heart = wild(level)
    ranks = Counter(c // 4 for c in hand if c != heart)
    bombs = [m for m in moves if m.kind in BOMBS]
    bombs.sort(key=lambda m: (m.cards.count(heart), -m.strength(level)[0],
                              sum(ranks[c // 4] for c in m.cards)))
    free = list(hand)
    stock = []
    for m in bombs:
        remaining = free.copy()
        try:
            for c in m.cards:
                remaining.remove(c)
        except ValueError:
            continue
        free = remaining
        stock.append(m)
    return stock, free


def compare(obs: Observation) -> Comparison:
    if len(obs.moves) == 1:
        return Comparison((0,), {}, "forced", "只有一种合法出法。")
    proof = solve(obs) or security(obs)
    if proof:
        mode = "exact" if len(obs.order) == 2 else "security"
        return Comparison(proof.best, dict(enumerate(proof.values)), mode, proof.proof)

    hand = obs.hand
    k = len(hand)
    finish = tuple(i for i, m in enumerate(obs.moves) if len(m.cards) == k)
    if finish:
        return Comparison(finish, {}, "finish", "优先一次走完，锁定个人名次。")
    mate = obs.seat ^ 2
    last = obs.counts[mate]
    friend = obs.leader == mate
    if friend and (last <= 4 or obs.target.kind in BOMBS):
        return Comparison((0,), {}, "partner", "对家只余少量牌、已走完或正用炸弹控牌，优先让牌。")

    level = obs.level
    heart = wild(level)
    enemies = [n for i, n in enumerate(obs.counts) if i % 2 != obs.seat % 2 and n]
    danger = min(enemies, default=27)
    urgent = danger <= 5
    lead = obs.target is None
    # For larger hands only protect currently playable bombs. For smaller
    # hands all lead shapes also provide an exact one-group remainder test.
    possible = legal(hand, level) if k <= 12 else obs.moves
    groups = {m.cards for m in possible} if k <= 12 else set()
    stock, free = _reserve(hand, possible, level)
    free_faces = Counter(free)
    free_ranks = Counter(c // 4 for c in free)
    reserved = {m.cards for m in stock}
    if not free:
        indices = {m: i for i, m in enumerate(obs.moves)}
        for m in stock:
            if m in indices:
                return Comparison((indices[m],), {}, "chain", "全手已能分成互不重叠的炸弹，先争牌权。")

    def score(m):
        if m == PASS:
            if friend:
                return 200 if obs.target.strength(level)[1] >= 11 else 13
            return 0
        tier, p = m.strength(level)
        n = len(m.cards)
        if groups:
            left = list(hand)
            for c in m.cards:
                left.remove(c)
            if tuple(left) in groups:
                return 500 + 20 * tier + p - 0.4 * n
        if tier:
            if lead or friend:
                return -300
            if m.cards not in reserved:
                return -60
            bonus = 7 if len(stock) >= 2 or urgent or len(free) <= 7 else -20
            if danger <= 2:
                bonus += 18
            return bonus - tier * .7 - p * .1

        used = Counter(c // 4 for c in m.cards if c != heart)
        lost = sum(v > free_faces[c] for c, v in Counter(m.cards).items())
        splits = sum(count < free_ranks[r] for r, count in used.items())
        nw = m.cards.count(heart)
        if lead:
            high = sum(max(0, power(r, level) - 11) * num for r, num in used.items())
            value = 40 - 1.45 * p - 1.6 * high - 10 * splits - 65 * lost + 4 * n
            if m.kind == "straight":
                value += 4 * sum(free_ranks[r] == 1 for r in used) - 10
            if m.kind == "single":
                value += 8
            value -= 23 * nw
            if n in enemies and n <= 3:
                value -= 60
            if n == last and n <= 3:
                value += 65
        else:
            value = 23 + 3 * n - .8 * p - 14 * splits - 70 * lost - 25 * nw
            if urgent:
                value += 10 + 2 * p
            if friend:
                value -= 3
            if n == last and last <= 3:
                value -= 45
        if m.kind == "house":
            value -= .5 * power(m.pair, level)
        return value

    values = {i: score(m) for i, m in enumerate(obs.moves)}
    high = max(values.values())
    best = tuple(i for i, v in values.items() if v == high)
    return Comparison(best, values, "tempo",
                      f"可用炸弹中先留出 {len(stock)} 组互不重叠的牌，另有 {len(free)} 张。"
                      "对手余牌少、手里另有炸弹或接近收尾时，可主动争回牌权。"
                      "评分仅用于本手排序，既不是实际级分，也不是胜率。")


def choose(obs: Observation) -> int:
    return compare(obs).best[0]
