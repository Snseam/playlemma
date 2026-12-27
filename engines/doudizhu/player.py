"""Public-view policies. No State, seed, random rollout or opponent hand as input."""
from collections import Counter
from functools import lru_cache

from projects.doudizhu.rules import DECK, PASS, ROCKET, TRUMPS, Hand, Move, View, plays, remove

PROFILES = {"standard": "v2", "fast": "v1"}
OBJECTIVES = ("win", "net")


@lru_cache(maxsize=8192)
def min_leads(hand: Hand) -> int:
    """Minimum free leads to empty the hand. This disregards interruptions."""
    if not hand:
        return 0
    # Each partition has a block containing the smallest card. Put that block first.
    return 1 + min(min_leads(remove(hand, move.cards))
                   for move in plays(hand) if move.cards[0] == hand[0])


def _power(hand: Hand) -> int:
    c = Counter(hand)
    return (c[11] + 2 * c[12] + 3 * c[13] + 4 * c[14] + 3 * (c[13] and c[14])
            + 5 * sum(n == 4 for n in c.values()))


def _bid(v: View, independent: bool = False) -> list[tuple[int, str]]:
    power = _power(v.hand)
    levels = (7, 10, 14) if independent else (6, 9, 12)
    willing = sum(power >= cut for cut in levels)
    offer = willing if willing > v.bid else 0
    return [(-abs(m.rank - offer),
             f"手中 A、2、双王和炸弹合计 {power} 点控制力，叫分门槛为 "
             f"{'/'.join(map(str, levels))}。当前最高 {v.bid} 分，建议"
             f"{'叫 ' + str(offer) + ' 分' if offer else '不叫'}。") for m in v.actions]


def _independent(v: View) -> int:
    """A separate hand-written conservative opponent, without V1/V2 scoring or search."""
    if v.landlord is None:
        return _best(_bid(v, independent=True))
    for i, move in enumerate(v.actions):
        if len(move.cards) == len(v.hand):
            return i
    if v.target and v.allies(v.seat, v.leader):
        return 0
    c = Counter(v.hand)
    choices = []
    for i, m in enumerate(v.actions):
        if m == PASS:
            continue
        split = any(n < c[r] for r, n in Counter(m.cards).items())
        trump = m.kind in TRUMPS
        if v.target and trump and len(v.hand) > 6 and v.counts[v.leader] > 3:
            continue
        choices.append(((trump, split, m.cards[0] if not v.target else m.rank, -len(m.cards)), i))
    return min(choices)[1] if choices else 0


def _rush(v: View) -> int:
    """V0 plays as many cards as possible on lead, always covers if able."""
    if v.landlord is None:
        return _best(_bid(v))
    return min(range(len(v.actions)), key=lambda i: (
        len(v.actions[i].cards) != len(v.hand), v.actions[i] == PASS,
        v.actions[i].kind in TRUMPS, -len(v.actions[i].cards), v.actions[i].rank))


def _locked(v: View, move: Move) -> bool:
    """Sufficient proof that even a hostile allocation cannot overcall this trump."""
    if move == ROCKET:
        return True
    if move.kind != "bomb":
        return False
    unseen = Counter(DECK)
    unseen.subtract(v.hand)
    for _, played in v.history:
        unseen.subtract(played.cards)
    largest = max(n for i, n in enumerate(v.counts) if i != v.seat)
    rocket = largest >= 2 and unseen[13] and unseen[14]
    higher = largest >= 4 and any(n == 4 and r > move.rank for r, n in unseen.items())
    return not (rocket or higher)


def evaluate(v: View, objective: str = "win", *, advanced: bool = True, always_yield: bool = False) -> list[tuple[int, str]]:
    if objective not in OBJECTIVES:
        raise ValueError("不支持的分析目标")
    if v.landlord is None:
        return _bid(v)
    c = Counter(v.hand)
    ally_leads = v.leader is not None and v.allies(v.seat, v.leader)
    next_seat = (v.seat + 1) % 3
    next_ally = v.allies(v.seat, next_seat)
    threat = min(n for seat, n in enumerate(v.counts) if not v.allies(v.seat, seat))
    small = advanced and len(v.hand) <= 8 and len(v.actions) > 1
    plan = min_leads(v.hand) if small else None
    ranked = []
    for m in v.actions:
        trump = m.kind in TRUMPS
        if len(m.cards) == len(v.hand):
            ranked.append((10000 + 100 * trump, "本手出完，己方立即取胜。" +
                           ("炸弹或王炸再翻倍。" if trump else "")))
            continue
        if m == PASS:
            if advanced and ally_leads and (
                always_yield or v.counts[v.leader] <= 3 or (next_ally and len(v.hand) > v.counts[v.leader])
                or v.target.rank >= 11
            ):
                ranked.append((370, "队友当前最大，放行保留自己的大牌，让队友争取继续领出。"))
            else:
                ranked.append((0, "过牌保留手牌，若无人压过，当前最大者将重新领出。"))
            continue
        used = Counter(m.cards)
        count = len(m.cards)
        notes = []
        if v.target:
            score = 112 - 7 * m.rank
            notes.append("同型跟牌优先节省大牌" if not trump else "用炸弹或王炸争回牌权")
        else:
            score = 26 * count - 6 * m.rank
            notes.append(f"领出 {count} 张，兼顾主牌大小")
        split = sum({2: 44, 3: 74, 4: 180}[c[r]] for r, n in used.items() if n < c[r])
        if c[13] and c[14] and bool(used[13]) != bool(used[14]):
            split += 130
        if split:
            score -= split
            notes.append("会拆开原有组合")
        if m.kind in ("triple_one", "triple_pair", "plane_one", "plane_pair", "four_two", "four_pairs"):
            high = sum(max(0, r - 7) * n for r, n in used.items() if r != m.rank and n < 3)
            score -= 9 * high
            if high:
                notes.append("带牌会消耗较大牌")
        if trump:
            score -= 172
            notes.append("这一炸令输赢都翻倍")
        if advanced:
            if small:
                rest = remove(v.hand, m.cards)
                remaining = min_leads(rest)
                score -= 92 * (remaining + 1 - plan)
                notes.append(f"若始终自由领出，余牌最少还需 {remaining} 手")
                if remaining == 1:
                    score += 125
                    if _locked(v, m):
                        last_trump = any(len(a.cards) == len(rest) and a.kind in TRUMPS for a in plays(rest))
                        score = (10100 + 100 * last_trump) if objective == "net" else 9600
                        notes.append("公开信息已排除更大的牌，收回牌权后一手走完" +
                                     ("并再翻倍" if last_trump else ""))
            if not v.target and next_ally and v.counts[next_seat] in (1, 2):
                if (m.kind, v.counts[next_seat]) in (("single", 1), ("pair", 2)):
                    score += 310 - 19 * m.rank
                    notes.append("给下家队友留接走机会")
            if not always_yield and ally_leads and not next_ally and m.kind in ("single", "pair") and m.rank < 11:
                score += 8 * m.rank
                notes.append("在地主之前抬高门槛，减少地主顺手出小牌的机会")
            if threat <= 2:
                if trump and not ally_leads:
                    score += 220
                    notes.append("对手接近走完，抢回牌权")
                if m.kind == "single" and threat == 1 and not next_ally:
                    score += 21 * m.rank - (0 if v.target else 235)
                    notes.append("对手报单，尽量不放小单")
                if v.target and not ally_leads:
                    score += 85
            if objective == "net" and trump and score < 9000:
                score += 80 if len(v.hand) - count <= 2 else -65
                notes.append("净分目标额外权衡翻倍风险")
        ranked.append((score, "，".join(notes) + "。"))
    return ranked


def _best(ranked: list[tuple[int, str]]) -> int:
    return max(range(len(ranked)), key=lambda i: ranked[i][0])


def choose(v: View, version: str) -> int:
    if version == "v0":
        return _rush(v)
    if version == "guard":
        return _independent(v)
    if version not in ("v1", "v2", "v2-pass"):
        raise ValueError("未知策略版本")
    if len(v.actions) == 1:
        return 0
    return _best(evaluate(v, advanced=version != "v1", always_yield=version == "v2-pass"))


def explain(v: View, objective: str) -> dict:
    ranked = evaluate(v, objective)
    best = _best(ranked)
    return {
        "choice": best,
        "best_indices": [i for i, item in enumerate(ranked) if item[0] == ranked[best][0]],
        "method": "公开叫分门槛" if v.landlord is None else "V2 牌型与协作评分，八张内搜索自由领出的最少手数",
        "exact": False,
        "actions": [{"index": i, "value": value, "reason": reason}
                    for i, (value, reason) in enumerate(ranked)],
        "note": ("数值越高越推荐，仅供同一局面比较，不代表胜率或预计得分。"
                 "过牌不证明无牌可压。自由领出的最少手数忽略他人打断。"
                 + ("净分目标额外考虑炸弹翻倍。" if objective == "net" else "优先争取己方先出完。")),
    }
