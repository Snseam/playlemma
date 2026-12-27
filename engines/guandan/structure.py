"""Public-state V4: exact two-seat play and paired counterfactual rollouts."""
import json
from dataclasses import dataclass
from functools import cache
from itertools import takewhile
from pathlib import Path
from random import Random

from projects.guandan.cards import PASS, wild
from projects.guandan.game import State
from .endgame import guaranteed, solve, security, unseen
from .rerank import FEATURES, Reranker
from .policy import _evaluate, choose as baseline, OBJECTIVES

WORLDS = 10


@cache
def prior():
    weights = json.loads(Path(__file__).with_name("v3.json").read_text())
    if weights["features"] != list(FEATURES):
        raise ValueError("V3 特征顺序不兼容")
    return Reranker(tuple(weights["coefficients"]), weights["margin"])


@dataclass(frozen=True, slots=True)
class Comparison:
    best: tuple[int, ...]
    values: dict[int, float]
    mode: str
    note: str


def _shortlist(obs, goal):
    score = _evaluate(obs, True, goal, False)
    ranked = sorted(range(len(obs.moves)), key=lambda i: -score[i].value)
    candidates = [prior()(obs), ranked[0]]
    if obs.moves[0] == PASS:
        candidates.append(0)
    candidates.append(max(ranked, key=lambda i: obs.moves[i].strength(obs.level)))
    candidates.extend(ranked)
    seen = set()
    indices = []
    for i in candidates:
        m = obs.moves[i]
        key = (m.kind, m.rank, tuple(c // 4 for c in m.cards),
               m.cards.count(wild(obs.level)), score[i].value)
        if key not in seen:
            seen.add(key)
            indices.append(i)
        if len(indices) == 3:
            break
    return indices


def _worlds(obs, count):
    """Uniform conditional on counts and known faces, not a posterior on play."""
    pool = list(unseen(obs))
    rng = Random(924221 + sum((i+1) * c for i, c in enumerate(obs.hand)))
    passes = 0
    if obs.target:
        passes = sum(1 for _ in takewhile(lambda row: row[1] == PASS, reversed(obs.history)))
    for _ in range(count):
        rng.shuffle(pool)
        offset = 0
        hands = []
        for seat, n in enumerate(obs.counts):
            if seat == obs.seat:
                hands.append(obs.hand)
            else:
                hands.append(tuple(sorted(pool[offset:offset+n])))
                offset += n
        yield State(tuple(hands), obs.seat, obs.level, target=obs.target,
                    leader=obs.leader, passes=passes, order=obs.order, history=obs.history)


def _finish(state, seat, goal):
    while state.turn is not None:
        if state.order and goal == "win":
            break
        if len(state.order) == 2 and state.order[0] % 2 == state.order[1] % 2:
            return 3 if state.order[0] % 2 == seat % 2 else -3
        obs = state.observe()
        state = state.play(baseline(obs, "fast"))
    if goal == "win":
        return 1 if state.order[0] % 2 == seat % 2 else -1
    return state.scores[seat]


def compare(obs, goal="net", include=None):
    if goal not in OBJECTIVES or (include is not None and
                                 (type(include) is not int or not 0 <= include < len(obs.moves))):
        raise ValueError("目标或动作编号无效")
    if goal == "win" and obs.order:
        won = obs.order[0] % 2 == obs.seat % 2
        ids = tuple(range(len(obs.moves)))
        return Comparison(ids, dict.fromkeys(ids, 1 if won else -1), "exact",
                          "本副头游已确定。所有出法对头游目标相同，仍会影响队伍级分。")
    cert = solve(obs)
    if cert:
        return Comparison(cert.best, dict(enumerate(cert.values)), "exact",
                          f"{cert.proof} 展开 {cert.nodes} 个局面。")
    robust = security(obs)
    if robust:
        return Comparison(robust.best, dict(enumerate(robust.values)), "security",
                          f"{robust.proof} 展开 {robust.nodes} 个信息集。")
    if not obs.tribute and not obs.resisted and len(obs.order) < 2:
        forced = guaranteed(obs) if goal == "win" or obs.order == (obs.seat ^ 2,) else ()
        if forced:
            outcome = 1 if goal == "win" else 3
            return Comparison(forced, dict.fromkeys(forced, outcome), "bound",
                              "可立即走完，或出一手无人能压的牌、再一手走完。"
                              "这条路线达到目标上界，其他路线未必更差。")
        if (len(obs.moves) > 1 and 2 <= len(obs.hand) <= 9 and sum(obs.counts) <= 24
                and not any(len(m.cards) == len(obs.hand) for m in obs.moves)):
            subset = _shortlist(obs, goal)
            scores = dict.fromkeys(subset, 0)
            for state in _worlds(obs, WORLDS):
                for index in subset:
                    scores[index] += _finish(state.play(index), obs.seat, goal)
            high = max(scores.values())
            best = tuple(i for i in subset if scores[i] == high)
            return Comparison(best, {i: v/WORLDS for i, v in scores.items()}, "sample",
                              f"按余牌数随机分配未见牌，共用 {WORLDS} 组样本，后续各座由 V1 续打。"
                              "未按历史出牌意图修正分布，样本均值仅作参考。")
    return None


def choose(obs, goal="net"):
    if len(obs.moves) == 1:
        return 0
    comparison = compare(obs, goal)
    if comparison is None:
        return prior()(obs) if goal == "net" else baseline(obs, goal=goal)
    return comparison.best[0]
