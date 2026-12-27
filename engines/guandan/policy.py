"""Deterministic public-view players. Scores are ordinal heuristics, not odds."""
from collections import Counter
from dataclasses import dataclass

from projects.guandan.cards import BOMBS, Move, PASS, wild
from projects.guandan.game import Observation
from .search import LeadSearch

OBJECTIVES = ("net", "win")


def greedy(obs: Observation) -> int:
    """V0: shed as many cards as possible, breaking ties by weaker plays."""
    return min(range(len(obs.moves)), key=lambda i: (
        -len(obs.moves[i].cards), obs.moves[i].strength(obs.level)))


@dataclass(frozen=True, slots=True)
class Evaluation:
    value: int
    reason: str


def _rank_counts(cards, heart):
    return Counter(c // 4 for c in cards if c != heart)


def _evaluate(obs: Observation, advanced: bool, goal: str, explain: bool):
    """V1 uses groups and partner control. V2 also searches and considers pace."""
    heart = wild(obs.level)
    counts = _rank_counts(obs.hand, heart)
    mate = obs.seat ^ 2
    friendly = obs.leader == mate
    enemies = [n for i, n in enumerate(obs.counts) if n and (i ^ obs.seat) & 1]
    danger = min(enemies, default=27) if advanced else 27
    net = goal == "net"
    search = LeadSearch(obs.hand, obs.level) if advanced and len(obs.hand) <= 9 else None
    before = search.minimum(obs.hand) if search else None
    # A suit choice can change the future availability of a straight flush.
    # Prefer preserving the last copy of each of its natural faces.
    protected = set()
    if advanced and obs.target is None and not search:
        protected = {c for m in obs.moves if m.kind == "flush" for c in m.cards
                     if c != heart and obs.hand.count(c) == 1}
    cache = {}

    def evaluate(move: Move):
        if move == PASS:
            if len(obs.moves) == 1:
                return Evaluation(0, "没有更大的同类牌或可用炸弹，只能过牌。")
            if friendly:
                return Evaluation(60 if obs.counts[mate] else 45, "让对家保留牌权，走完后可接风。")
            if danger <= 2:
                return Evaluation(-35 if net else -50, "对方只余一两张，放过有被先走的风险。")
            return Evaluation(0, "过牌可保留手牌结构，但要让出本次压制机会。")
        if len(move.cards) == len(obs.hand):
            return Evaluation(1000, "一次出完，立即锁定本人的当前名次。")

        # Many declarations differ only in interchangeable suits. Do not
        # collapse those when exact suit-sensitive endgame search is active.
        n = len(move.cards)
        tier, rank = move.strength(obs.level)
        nw = move.cards.count(heart)
        lost = sum(c in protected for c in move.cards) if protected else 0
        key = (move.kind, rank, nw, lost, move.cards if search else
               tuple(c // 4 for c in move.cards if c != heart))
        if key in cache:
            return cache[key]

        parts = _rank_counts(move.cards, heart)
        broken = sum(1 for r, used in parts.items() if counts[r] >= 4 and counts[r] > used)
        splits = sum(1 for r, used in parts.items() if 1 < counts[r] < 4 and counts[r] > used)
        score = 12 + 9 * n - rank - 35 * broken - 10 * splits - 10 * nw - 6 * lost
        why = []
        if explain:
            why.append(f"{move.label()}出{n}张")
            if move.kind not in BOMBS:
                if danger <= 3 and obs.target is not None and not friendly:
                    why.append("优先用大牌封堵")
                else:
                    why.append("同等条件下先走小牌")
            if broken or splits:
                why.append(f"拆{broken}组炸弹、{splits}组对子或三张")
            if nw:
                why.append(f"用{nw}张红桃级牌")
            if lost:
                why.append("动用同花顺素材")
        if move.kind in BOMBS:
            score -= 55 + 2 * tier
            if explain:
                why.append("消耗炸弹")
        if friendly:
            score -= 70 if net else 52
            if explain:
                why.append("会压过对家")
        if search:
            after = search.after(obs.hand, move.cards)
            score += 26 * (before - after - 1)
            if after == 1:
                score += 45
            if explain:
                why.append(f"连续领出时余牌最少{after}手")
        if advanced and not friendly:
            if obs.target is None:
                if n == danger and danger <= 3:
                    score -= 23
                    if explain:
                        why.append("张数正好给对方收尾机会")
                if n == obs.counts[mate] and n <= 3 and net:
                    score += 16
                    if explain:
                        why.append("张数适合给对家接手")
            elif danger <= 3:
                score += 10 + 2 * rank
                if explain:
                    why.append("对方余牌少，拦截权重提高")
        result = Evaluation(score, "，".join(why) + "。" if explain else "")
        cache[key] = result
        return result

    return [evaluate(m) for m in obs.moves]


def choose(obs: Observation, profile: str = "standard", goal: str = "net") -> int:
    if profile not in ("standard", "fast") or goal not in OBJECTIVES:
        raise ValueError("未知策略或目标")
    if len(obs.moves) == 1:
        return 0
    scores = _evaluate(obs, profile == "standard", goal, False)
    return max(range(len(scores)), key=lambda i: scores[i].value)


def analyze(obs: Observation, goal: str, include: int | None = None) -> dict:
    if goal not in OBJECTIVES:
        raise ValueError("未知目标")
    if include is not None and (type(include) is not int or not 0 <= include < len(obs.moves)):
        raise ValueError("非法动作序号")
    scores = _evaluate(obs, True, goal, True)
    high = max(e.value for e in scores)
    best = [i for i, e in enumerate(scores) if e.value == high]
    target = "队伍升级分" if goal == "net" else "队伍头游"
    return {
        "choice": best[0], "best_indices": best, "exact": False,
        "method": f"V2 · {target} · 公开牌势评分" + ("与余牌分组搜索" if len(obs.hand) <= 9 else ""),
        "actions": [{"index": i, "value": e.value, "reason": e.reason}
                    for i, e in enumerate(scores)],
        "note": "分数仅用于本手排序，越高越好，不代表胜率或期望升级分。"
                "余牌最少手数只在每次都能领出的假设下精确，实战还会被压制。",
    }
