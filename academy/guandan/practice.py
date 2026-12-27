"""Public questions, rule answers, and exact uninterrupted-lead exercises."""
from dataclasses import dataclass
from functools import cache
from math import comb

from engines.guandan.search import LeadSearch
from projects.guandan.cards import legal, parse, show


@dataclass(frozen=True)
class Question:
    id: str
    title: str
    question: str
    hand: str
    options: tuple[str, ...]
    best: tuple[int, ...]
    explanation: str
    costs: tuple[int, ...] = ()


_RULES = (
    Question("level", "入门 · 级牌排在哪里",
             "打 7，对方出单张 A。要压住又保留更强的单牌，该出哪张？",
             "♠6 ♣7 小王 大王", ("♠6", "♣7", "小王", "大王"), (1,),
             "打 7 时单张从大到小是大王、小王、7、A、K……。♠6 不够大，♣7 刚好管住 A，还能留下双王。"),
    Question("wild", "入门 · 谁能变成王",
             "打 5，手里有一张红桃 5。哪种声明能作为对子合法领出？",
             "♥5 ♠9 大王 小王", ("红桃 5 配大王", "大小王一对", "红桃 5 配 9"), (2,),
             "红桃级牌能配 2 到 A，不能配王。大小王不同点，只有两张同色王能作王对。"),
    Question("ace", "入门 · A 的两端",
             "打 9。哪一组能声明成普通顺子？",
             "♠K ♠A ♣2 ♦3 ♣4 ♠5", ("K A 2 3 4", "A 2 3 4 5", "K A 3 4 5"), (1,),
             "A 可以在 2 前，也可以在 K 后，每条顺子只能选一端。A2345 最小，10JQKA 最大。"),
    Question("bomb", "进阶 · 同花顺的分界",
             "打 6，对方出了五张 A 炸。要用最小的可行炸弹压住，选哪一手？",
             "♠3 ♠4 ♠5 ♠6 ♠7 ♠8 ♠8 ♥8 ♥8 ♣8 ♦8 ♠6 ♣6 ♦6 ♦6",
             ("五张 6 炸", "黑桃 3 至 7 同花顺", "六张 8 炸"), (0,),
             "同张数炸弹先比点数，级牌 6 大于 A。五张 6 炸已经够用，同花顺更大，六炸又比同花顺大。"),
    Question("relay", "进阶 · 谁来接风",
             "你坐 1 号。3 号对家用最后一张 K 走完，4 号过。若你也过，2 号随后过，下一手谁领？",
             "♠3 ♥3 ♣A", ("4 号", "2 号", "1 号"), (2,),
             "最后出牌的 3 号已走完，所有仍在场的人都放过，牌权交给仍有牌的对家 1 号。若 2 号压过，接风条件就消失。"),
    Question("score", "进阶 · 争二还是争三",
             "你方已拿头游。对家若从末游追到三游，本副队伍升级分会变多少？",
             "", ("多 1 级", "多 2 级", "不变"), (0,),
             "对家是二游、三游、末游时分别得 3、2、1 级分。末游变三游，队伍从 1 分变 2 分。"),
    Question("tribute", "进阶 · 双下如何抗贡",
             "上一副你和对家双下。本副你拿一张大王，对家也拿一张大王。按本版自动进贡规则，谁先领？",
             "大王", ("由你先领", "由上副头游先领", "由上副二游先领"), (1,),
             "双下时合计两张大王即可抗贡，不必集中在一人手中。抗贡不换牌，由上副头游起手。"),
    Question("pressure", "进阶 · 先看对手能不能接",
             "打 2，你自由领出。两名对手都只余一张，对家已走完。你要保证先于两名对手走完，先出什么？",
             "♠4 ♥4 ♣7", ("单张 7", "一对 4", "单张 4"), (1,),
             "对手各一张，既没有对子也没有炸弹。先出对 4，收回牌权再出 7。若先出单牌，对手只要有更大单牌就能先走。"),
)


def _partition(qid, title, hand, choices):
    cards = parse(hand)
    search = LeadSearch(cards, 2)
    options, costs, lines = [], [], []
    for faces, kind, rank in choices:
        move = next(m for m in legal(cards, 2) if m.cards == parse(faces)
                    and m.kind == kind and m.rank == rank)
        label = move.label() + " " + " ".join(show(move.cards))
        options.append(label)
        left = list(cards)
        for c in move.cards:
            left.remove(c)
        cost = 1 + search.minimum(tuple(left))
        costs.append(cost)
        path = []
        while left:
            h = tuple(left)
            step = next(m for m in legal(h, 2)
                        if search.after(h, m.cards) + 1 == search.minimum(h))
            path.append(step.label())
            for c in step.cards:
                left.remove(c)
        lines.append(f"先出{label}，再出{'、'.join(path)}，共{cost}手。")
    best = tuple(i for i, cost in enumerate(costs) if cost == min(costs))
    return Question(qid, "计算 · " + title,
                    "打 2，你自由领出。假设别人始终过牌，哪种起手能让总手数最少？可有并列答案。",
                    hand, tuple(options), best,
                    "逐一枚举余牌的合法分组。\n" + "\n".join(lines)
                    + "\n损失按多出的手数计。若有人能压牌，实际牌权还需另算。",
                    tuple(costs))


@cache
def _bank():
    questions = [
        *_RULES,
        _partition("split", "留炸还是拆炸", "♠3 ♥3 ♣3 ♦3 ♠4 ♠5 ♠6 ♣7",
                   (("♠3 ♥3 ♣3 ♦3", "bomb", 3), ("♠3 ♠4 ♠5 ♠6 ♣7", "straight", 7),
                    ("♣7", "single", 7))),
        _partition("flush", "红桃级牌该补哪一段", "♥2 ♠3 ♠4 ♠5 ♠6 ♣7 ♦7 ♣8 ♦8",
                   (("♥2 ♠6 ♣7 ♦7 ♣8 ♦8", "pairs", 8),
                    ("♥2 ♠3 ♠4 ♠5 ♠6", "flush", 7),
                    ("♥2 ♠5 ♠6 ♣7 ♣8", "straight", 9))),
        _partition("twoways", "同样是五张顺子", "♠3 ♥3 ♣4 ♦4 ♠5 ♠6 ♠7 ♥2",
                   (("♠3 ♣4 ♠5 ♠6 ♠7", "straight", 7),
                    ("♥2 ♠3 ♣4 ♠5 ♠6", "straight", 6),
                    ("♥2 ♠3 ♠5 ♠6 ♠7", "flush", 7))),
        _partition("acepairs", "A 放在最低端", "♠K ♠A ♣2 ♥2 ♣3 ♠3 ♣4 ♠4",
                   (("♥2 ♣2 ♠3 ♣3 ♠4 ♣4", "pairs", 4),
                    ("♥2 ♣2 ♠3 ♠4 ♠A", "straight", 5),
                    ("♠3", "single", 3))),
    ]
    pairs = comb(108, 2)
    together = 2 * comb(27, 2)
    questions.append(Question(
        "odds", "推演 · 双下抗贡的概率",
        "上一副双下。新牌均匀洗发，每人 27 张，尚未看牌。两名进贡方合计拿到两张大王的概率是多少？",
        "", ("约 12.1%", "约 24.8%", "约 50%"), (1,),
        f"两张大王的位置共有 {pairs} 种，进贡方占 54 个位置，两张都在其中有 {comb(54, 2)} 种。"
        f"概率为 {comb(54, 2) / pairs:.3%}。只算两王同在某个进贡者手里将得到 {together / pairs:.3%}，"
        "漏掉了每人一张的情形。"))
    return {q.id: q for q in questions}


def lessons():
    return [dict(id=q.id, title=q.title, question=q.question,
                 hand=q.hand.split(), options=list(q.options)) for q in _bank().values()]


def grade(lesson_id, index):
    if lesson_id not in _bank():
        raise ValueError("题目不存在")
    q = _bank()[lesson_id]
    if type(index) is not int or not 0 <= index < len(q.options):
        raise ValueError("选项无效")
    return dict(correct=index in q.best, best_indices=list(q.best), explanation=q.explanation,
                regret=q.costs[index] - min(q.costs) if q.costs else None)
