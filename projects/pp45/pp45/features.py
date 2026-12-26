"""Auditable features available to the acting player only. No hidden seed or hand."""
from __future__ import annotations
from functools import lru_cache

from .engine import Hand, plays, remove
from .player import View, label


@lru_cache(maxsize=100000)
def min_leads(hand: Hand) -> int:
    """Unopposed leads, ignoring report-single, including all short finishes."""
    if not hand:
        return 0
    best = len(hand)
    for m in sorted(plays(hand), key=lambda m: -len(m.cards)):
        if len(m.cards) == len(hand):
            return 1
        best = min(best, 1 + min_leads(remove(hand, m.cards)))
        if best == 2:
            break
    return best


def advice(version):
    if version == "v1":
        return ("每项格式 编号=牌/余手数/回压%。余手数是假如连续自由领出时余牌最少几手，"
                "回压%是从未见实体牌抽样、排除违反必管记录后，对方下一步存在合法回应(含炸)的比例，"
                "非败率，?表示样本不足。先比较余手少、回压低、保留接管牌权的选择。"
                "余手0可立即赢。不要无意拆炸，若出炸后可走完或即使输仍净得更多，应优先赚炸分。"
                "敌余1时多张不可能被接，敌余2要防其对子或单张接走。")
    if version == "v2":
        return advice("v1") + (
            " 每项再加一列新增净分。报单精算是对符合公开记录的等权实体牌做最优续打，取最高分。"
            "其他估分由双方各自只看自己手牌的简易策略模拟到终局，按同批样本比较，存在偏差。"
            "重点复核高分项。留意全关30分、避免拆炸、避免给敌人一手收尾。分数接近时考虑留下大牌或完整牌型。"
            "头部列出估分最高的编号供核对，完整动作表在后，仍由你独立决定。")
    raise ValueError(version)


def annotated(v: View, version: str) -> str:
    from .belief import answer_rates
    n, rates = answer_rates(v.hand, v.opp_n, v.history, v.seat, v.actions, limit=96)
    extra = {}
    head = f"样本{n}"
    if version == "v2":
        from .forecast import estimates
        note, extra = estimates(v)
        head += " " + note
        if extra:
            top = sorted(range(len(v.actions)), key=lambda i: -extra[v.actions[i]])[:4]
            head += " 估分靠前 " + " ".join(
                f"#{i}({label(v.actions[i])},{extra[v.actions[i]]:+.2f})" for i in top)
    cells = []
    for i, m in enumerate(v.actions):
        left = remove(v.hand, m.cards)
        prob = f"{100*rates[m]:.0f}" if m in rates else "?"
        cell = f"{i}={label(m)}/{min_leads(left)}/{prob}"
        if extra:
            cell += f"/{extra[m]:+.2f}"
        cells.append(cell)
    return head + "\n" + " ".join(cells)
