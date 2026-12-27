"""Describe structural facts separately from the policy's learned ranking."""
from engines.doudizhu import compact, player
from projects.doudizhu.rules import PASS, TRUMPS, View, remove


def analyze(v: View, objective: str) -> dict:
    if objective != "win" or v.landlord is None:
        return player.explain(v, objective)
    values, certificate = compact.scores(v)
    best = max(range(len(values)), key=values.__getitem__)
    rows = []
    for i, m in enumerate(v.actions):
        reason = []
        rest = remove(v.hand, m.cards)
        if not rest:
            reason.append("本手出完，己方立即获胜")
        elif m == PASS:
            if v.allies(v.seat, v.leader):
                reason.append("队友当前最大，过牌让队友保留领出机会")
            else:
                reason.append("过牌保留手牌，若无人再压则对方领出")
        else:
            reason.append(f"出完还剩 {len(rest)} 张")
            if len(rest) <= 8:
                reason.append(f"若一直领出，最少再打 {player.min_leads(rest)} 手")
            if any(r in rest for r in m.cards):
                reason.append("会拆开同点组合")
        if m.kind in TRUMPS:
            reason.append("结算倍数翻倍")
        if certificate:
            won = certificate.values[i]
            if won is True:
                reason.append("存在只依靠随后公开动作的必胜走法，可应对所有相容分牌和跟牌")
            elif won is False:
                reason.append("存在阻止单座保证取胜的应对，仍可能赢")
            else:
                reason.append("搜索达到本手预算，未判定")
        rows.append({"index": i, "value": round(values[i], 6), "reason": "，".join(reason) + "。"})
    report = {
        "choice": best, "best_indices": [i for i, val in enumerate(values) if val == values[best]],
        "method": "V4 蒸馏策略与公开残局验证", "exact": False, "actions": rows,
        "note": ("分值只给当前动作排序，不是概率。结构说明用余牌直接计算。"
                 "确定能走完加 2000 分，证明能保胜加 1000 分。"),
    }
    if certificate:
        report["proof"] = {"complete": certificate.complete, "nodes": certificate.nodes,
                           "guaranteed_indices": list(certificate.winners)}
        report["note"] += (f"检查了 {certificate.nodes} 个公开局面。保胜要求无论其他两座如何合法出牌，"
                           "当前座位都有办法让己方获胜，农民也不能假定队友会配合。")
    return report
