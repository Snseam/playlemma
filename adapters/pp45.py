"""PP45 bindings. The referee alone knows both hands, even during review."""
from functools import cache
import json
from pathlib import Path

from engines.pp45 import solve
from academy.pp45 import train
from pp45.endings import bomb_case
from pp45.engine import deal, show
from pp45.player import View, label


def info():
    return dict(id="pp45", name="跑得快", rules="qsai2_pp45_v1", seats=2,
                profiles=["standard", "fast", "net", "win", "balanced"],
                profile_names={"standard": "V12 deep", "fast": "V11 快速",
                               "net": "净分策略", "win": "胜率策略", "balanced": "综合策略"},
                objectives=list(train.OBJECTIVES), lesson_objectives=list(train.OBJECTIVES),
                description="双人 45 张，每人 15 张。能管必管，对手报单时出单须出最大牌。有效炸弹另计 10 分。")


def new_game(seed):
    return deal(seed)


def turn(state):
    return state.turn if state.winner is None else None


def _move(move):
    return dict(label=label(move), cards=list(show(move.cards)))


def view(state, seat):
    return dict(hand=list(show(state.hands[seat])), counts=list(map(len, state.hands)),
                history=[dict(seat=i, **_move(m)) for i, m in state.history],
                roles=["玩家一", "玩家二"], bombs=list(state.bombs),
                prompt="本局结束" if state.winner is not None else
                       "请管住" + label(state.target) if state.target else "自由领出")


def actions(state):
    return [_move(m) for m in state.actions()]


def play(state, index):
    legal = state.actions()
    if type(index) is not int or not 0 <= index < len(legal):
        raise ValueError("出牌编号无效")
    return state.play(legal[index])


def choose(state, profile):
    v = View.from_state(state)
    if profile == "standard":
        from v12.deep import choose as actor
    elif profile == "fast":
        from v11.player import choose as actor
    else:
        return solve(v, profile).choice
    return actor(v)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("策略快照有重复字段")
    return fields


def read_champion(path):
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return validate_champion(json.loads(raw, object_pairs_hook=_unique_fields))


def validate_champion(data):
    from evolution.pp_publish import validate_champion as validate
    return validate(data)


def choose_champion(state, model):
    from evolution.pp_publish import choose
    return choose(View.from_state(state), model)


def analyze(state, objective, include=None):
    report = solve(View.from_state(state), objective, include=include)
    rows = []
    for a in report.actions:
        reason = "" if a.net is None else (
            f"期望新增净分 {float(a.net):+.2f}，先出完率 {float(a.win):.1%}")
        rows.append(dict(index=a.index, value=None if a.utility is None else float(a.utility),
                         reason=reason))
    note = {
        "exact-one-card": f"枚举 {report.worlds} 张与公开历史相容的未见实体牌，每张等权。已结算的炸弹分不计入比较。",
        "forced": "只有一种合法出法，无需估值。",
        "network-fallback": "未找到相容样本，仅显示网络建议，不计算损失。",
        "v12-common-world-rollout": (
            f"在相同的 {report.worlds} 组暗牌样本上比较了 {len(rows)}/{report.legal_actions} 种出法。"
            "采用 V12 续打估计，未搜索的动作没有估值。"),
    }[report.method]
    return dict(choice=report.choice, best_indices=list(report.best_indices), method=report.method,
                exact=report.exact, actions=rows, note=note)


def result(state):
    return dict(scores=list(state.scores), summary=f"玩家{('一', '二')[state.winner]}先出完，"
                f"有效炸弹 {state.bombs[0]} 比 {state.bombs[1]}。")


@cache
def _questions():
    first = train.public_question(View.from_state(bomb_case()))
    return [first, *train.load_jsonl(train.HERE / "data/questions.jsonl")]


@cache
def _answers():
    first = train.solve(_questions()[0])
    return {a["id"]: a for a in [first, *train.load_jsonl(train.HERE / "data/answers.jsonl")]}


@cache
def lessons():
    public = []
    for number, q in enumerate(_questions()):
        target = "需要管住" + label(train.read_move(q["target"])) if q["target"] else "自由领出"
        history = " → ".join(("我" if row["actor"] == "me" else "对方") +
                             label(train.read_move(row["move"])) for row in q["history"])
        public.append(dict(id=q["id"], title=f"报单残局 {number:02}" if number else "直接走完，还是先炸？",
                           question=f"对手只剩一张，你{target}。按照选定的目标，这手怎么出？",
                           hand=list(q["hand"]), options=[a["label"] for a in q["actions"]],
                           history=history))
    return public


def grade(lesson_id, index, objective="net"):
    answers = _answers()
    grade = train.grade_submission(dict(id=lesson_id, action_id=index, objective=objective), answers)
    answer = answers[lesson_id]
    data = answer["objectives"][objective]
    names = next(q["options"] for q in lessons() if q["id"] == lesson_id)
    lines = [answer["explanation"][0]]
    if lesson_id == _questions()[0]["id"]:
        lines.append("四带三走完得 1 分。先炸能收 10 分，但还要依次出 5、4、3。"
                     "按公开历史相容的 16 张牌等权，先炸的新增净分期望为 145/16，先出完率为 5/16。")
    lines.append(answer["explanation"][3 + train.OBJECTIVES.index(objective)])
    for i in dict.fromkeys((index, data["choice"])):
        row = data["action_values"][i]
        lines.append(f"{names[i]} 的期望新增净分为 {row['expected_net_fraction']}，"
                     f"先出完率为 {row['win_probability_fraction']}。")
    return dict(correct=grade["optimal"], best_indices=data["optimal_action_ids"],
                explanation="\n".join(lines), regret=data["action_values"][index]["regret"])
