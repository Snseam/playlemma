"""Live compact policy with independently bounded, short public endings."""
from engines.doudizhu import compact, worlds
from projects.doudizhu.rules import View


def bounded(v: View):
    if (v.landlord is None or len(v.actions) < 2 or sum(v.counts) > 8
            or any(len(m.cards) == len(v.hand) for m in v.actions)):
        return None
    return worlds.prove(v)


def choose(v: View, result=None):
    if result is None:
        result = bounded(v)
    if not result or not result["closed"]:
        return compact.choose(v)
    if len(result["optimal_indices"]) == 1:
        return result["optimal_indices"][0]
    values = compact.predict(v)
    return max(result["optimal_indices"], key=values.__getitem__)


def explain(v: View, result):
    # Exact values refer only to the explicitly stated auxiliary game.
    denom = result["mass"]
    all_tight = all(a["lower"] == a["upper"] for a in result["actions"])
    rows = []
    for i, action in enumerate(result["actions"]):
        a, b = action["lower"], action["upper"]
        if a == b:
            reason = f"同一公开策略能保住 {a}/{denom} 的分牌权重，允许看穿暗牌的上界也是 {b}/{denom}。"
        else:
            reason = f"可实现下界为 {a}/{denom}，允许看穿暗牌的上界为 {b}/{denom}。"
        rows.append({"index": i, "value": a / denom if a == b else None, "reason": reason})
    return {
        "choice": choose(v, result), "best_indices": result["optimal_indices"],
        "exact": all_tight, "method": "八张内公开策略与全知上界比对", "actions": rows,
        "note": (f"枚举 {result['worlds']} 种分牌。先保留地主必持底牌，其他未见实体牌等权分配。"
                 "另外两座按知晓分牌且对我最不利的方式出牌，包括可能不配合的队友。"
                 "数值仅针对这个假设，不是实际牌手胜率。"),
        "proof": {"worlds": result["worlds"], "lower": result["lower"], "upper": result["upper"],
                  "guaranteed_indices": [i for i, a in enumerate(result["actions"]) if a["guarantee"]]},
    }
