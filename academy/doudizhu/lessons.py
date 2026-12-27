"""Public exercises with separately computed answers and auditable explanations."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

from engines.doudizhu.player import min_leads
from projects.doudizhu.rules import Hand, cards, parse, plays, remove


@dataclass(frozen=True, slots=True)
class Lesson:
    id: str
    title: str
    question: str
    hand: Hand
    options: tuple[str, ...]
    best: tuple[int, ...]
    explanation: str
    losses: tuple[int, ...] | None = None


def _partition(number: int, hand_text: str, starts: tuple[str, ...]) -> Lesson:
    hand = parse(hand_text)
    options, totals, lines = [], [], []
    for text in starts:
        move = next(m for m in plays(hand) if m.cards == parse(text))
        rest = remove(hand, move.cards)
        cost = 1 + min_leads(rest)
        route = []
        while rest:
            follow = next(m for m in plays(rest)
                          if min_leads(remove(rest, m.cards)) + 1 == min_leads(rest))
            route.append(" ".join(cards(follow.cards)))
            rest = remove(rest, follow.cards)
        options.append(move.label + " " + " ".join(cards(move.cards)))
        totals.append(cost)
        follow_up = "，再出 " + " → ".join(route) if route else "，直接走完"
        lines.append(f"先出{options[-1]}{follow_up}，共 {cost} 手。")
    minimum = min(totals)
    return Lesson(
        f"plan-{number}", f"进阶 · 拆牌 {number}",
        "你自由领出。假设其他两家始终过牌，以下哪种起手能用最少手数走完？并列均可。",
        hand, tuple(options), tuple(i for i, n in enumerate(totals) if n == minimum),
        "".join(lines) + "计算时枚举余牌能组成的牌型，逐手取最小值。实战被压后需重新评估。",
        tuple(n - minimum for n in totals),
    )


@lru_cache(maxsize=1)
def _bank() -> tuple[Lesson, ...]:
    # Condition on exactly one joker in 17 cards. Before any bids, the other
    # joker is uniformly distributed among the other 37 physical cards.
    ways = comb(37, 3)
    hits = comb(36, 2)
    rules = (
        Lesson("call", "入门 · 叫分", "上家叫了 2 分，轮到你。若要成为当前最高叫分者，应怎么叫？",
               parse("3344567789TJJKA2X"), ("跟叫 2 分", "叫 3 分", "不叫"), (1,),
               "叫分只能严格提高。叫 3 分立即成为地主，拿走并公开三张底牌。不叫会放弃本次叫分资格。"),
        Lesson("flight", "入门 · 飞机", "你自由领出，哪一手能立即出完？",
               parse("33344455"), ("出 333444", "出 3335", "出 33344455"), (2,),
               "3 和 4 构成连续的两组三张，单翼允许是一对 5。只打飞机不带牌还要再打一次对子。"),
        Lesson("partner", "入门 · 让队友领牌",
               "农民队友出单 8，地主已过。你也是农民，想让队友立即重新领出，应怎样做？",
               parse("39K"), ("出 K", "过牌", "出 9"), (1,),
               "连续两家过牌后，最后成功出牌者领新一轮。压过队友会把决策重新交给队友和地主。"),
        Lesson("sequence", "入门 · 顺子上限",
               "你领牌。以下哪一组是合法五张顺子？", parse("9TJQKA2X"),
               ("10 J Q K A", "J Q K A 2", "Q K A 2 小王"), (0,),
               "顺子从 3 到 A，至少五张。2 和大小王只能参与非连续部分。"),
        Lesson("bottom", "进阶 · 底牌里的大王",
               "均匀发牌后你有小王、没有大王，尚未叫分。三张底牌中有大王的概率是多少？",
               parse("3344567789TJJKA2X"), ("1/37", "3/54", "3/37"), (2,),
               f"手中 17 张已排除，剩 37 张。底牌有 C(37,3)={ways} 种，含大王的有 "
               f"C(36,2)={hits} 种，比值为 3/37。若已看到对手叫分，要进一步讨论其叫分策略。"),
        Lesson("counter", "进阶 · 反春天",
               "你是农民，地主只成功出过一次。底分 3、此前一炸。你现在用王炸走完，每位农民得多少？",
               parse("XY"), ("6 分", "12 分", "24 分"), (2,),
               "已有一炸、末手王炸、反春天各翻一倍。3 × 2³ = 24，两名农民各加 24，地主减 48。"),
        Lesson("trumps", "挑战 · 稳赢之后怎样多拿分",
               "你是地主且自由领出。底分 2，农民出过牌，尚无人炸过。两条路线都能赢，哪条让地主得分更高？",
               parse("3333XY"), ("四带两单一次走完", "先打王炸，再打四个 3"), (1,),
               "本规则允许双王作两张单翼，四带两单不翻倍，地主得 2 × 2 = 4。"
               "王炸必定收回牌权，最后四个 3 出完也翻倍，地主得 2 × 2 × 2² = 16，多 12 分。", (12, 0)),
    )
    plans = (
        ("33445567", ("34567", "334455", "33")),
        ("33344456", ("3334", "33344456", "5")),
        ("34567899", ("34567", "345678", "99")),
        ("33344556", ("33344", "3336", "4")),
        ("44445566", ("4444", "44445566", "44455")),
        ("JJJQKAXY", ("JJJQ", "XY", "J")),
        ("44556677", ("44", "445566", "44556677")),
        ("34566789", ("3456789", "66", "34567")),
    )
    reviews = (
        Lesson("block", "实战 · 小王能封住谁",
               "地主自由领出，两个农民各剩 1 张、10 张。根据公开记录，未见牌为 5 6 7 7 8 8 10 10 Q K 2。"
               "哪手能保证自己下轮继续领出并走完？", parse("6X"), ("先出 6", "先出小王"), (1,),
               "大王已经出现，未见牌没有四张同点。小王无人能压，两家过牌后 6 直接走完。"
               "若先出 6，下家手里的单张可能更大。存档里下家确实用 10 走完，这是复盘结果。"),
        Lesson("finish", "实战 · 地主如何收尾",
               "你是地主，底分 2，无人炸过，农民都已出过牌。下家出 J 后报单，另一家过牌且还剩 10 张。"
               "轮到你压 J。哪条路线不依赖暗牌就能保证赢得 8 分？", parse("KXY"),
               ("过牌", "出 K，留下王炸", "王炸，再出 K"), (2,),
               "王炸无人能压。两家过牌后，你领出最后一张 K 就结束，地主得 2 × 2 × 2 = 8 分。"
               "若先出 K，下家可能用 A 或 2 直接走完，届时没有再炸的机会。"),
        Lesson("risk", "实战 · 算清单张风险",
               "你是地主，打算用 K 压 J。下家仅剩 1 张，另一家有 10 张。未见牌是 6 6 7 7 8 8 Q Q A 2 2。"
               "假设每张未见实体牌落在下家手中的机会相同，下家能立刻压 K 走完的概率是多少？",
               parse("KXY"), ("2/6", "3/11", "2/11"), (1,),
               "能赢 K 的有一张 A、两张 2，共 3 张。11 张实体牌等权，风险为 3/11。"
               "这是单次接走的条件概率，算全局胜率还要考虑后续出法。牌手之前的选择也可能改变这些权重。"),
    )
    return rules + tuple(_partition(i, *entry) for i, entry in enumerate(plans, 1)) + reviews


def lessons() -> list[dict]:
    return [{"id": q.id, "title": q.title, "question": q.question,
             "hand": cards(q.hand), "options": list(q.options)} for q in _bank()]


def grade(lesson_id: str, index: int) -> dict:
    q = next((q for q in _bank() if q.id == lesson_id), None)
    if not q or type(index) is not int or not 0 <= index < len(q.options):
        raise ValueError("题号或选项无效")
    return {"correct": index in q.best, "best_indices": list(q.best), "explanation": q.explanation,
            "regret": None if q.losses is None else q.losses[index]}
