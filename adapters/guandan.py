"""JSON boundary for a GD108 deal. Never pass State to an engine or a lesson."""
import hashlib
import json
from pathlib import Path

from academy.guandan import practice
from engines.guandan import policy
from projects.guandan.cards import FACES, RANKS, show
from projects.guandan.game import RULES, State, deal, next_deal


def info():
    return dict(id="guandan", name="掼蛋", rules=RULES, seats=4,
                profiles=["standard", "fast"],
                profile_names={"standard": "V2 余牌搜索", "fast": "V1 快速配合"},
                objectives=list(policy.OBJECTIVES),
                description="四人两副牌，对家组队。从 2 起打，红桃级牌可配普通牌。"
                            "头游一方按对家名次升 3、2 或 1 级。")


def new_game(seed):
    return deal(seed)


def next_context(state):
    """Persist only public facts needed to settle the previous deal."""
    if state.passed_ace:
        return None
    return dict(order=list(state.order), levels=list(state.levels), level=state.level)


def continue_game(seed, context):
    if type(context) is not dict or set(context) != {"order", "levels", "level"}:
        raise ValueError("续局信息无效")
    order, levels, level = context["order"], context["levels"], context["level"]
    if (type(order) is not list or len(order) != 4 or any(type(i) is not int for i in order)
            or sorted(order) != [0, 1, 2, 3] or type(levels) is not list or len(levels) != 2
            or any(type(n) is not int or not 2 <= n <= 14 for n in levels)
            or type(level) is not int or level not in levels):
        raise ValueError("续局名次或级别无效")
    # next_deal reads only the final order and public levels. Keep all hands
    # empty in this settlement record, including the last player's hand.
    previous = State(hands=((),) * 4, turn=None, level=level,
                     levels=tuple(levels), order=tuple(order))
    return next_deal(previous, seed)


def turn(state):
    return state.turn


def _move(move):
    return dict(label=move.label(), cards=show(move.cards))


def view(state, seat):
    if type(seat) is not int or not 0 <= seat < 4:
        raise ValueError("座位无效")
    names = ("头游", "二游", "三游", "末游")
    roles = []
    for i in range(4):
        role = ("甲队" if i % 2 == 0 else "乙队") + f"·{i + 1}号"
        if i == seat ^ 2:
            role += "（对家）"
        if i in state.order:
            role += " · " + names[state.order.index(i)]
        roles.append(role)
    if state.turn is None:
        prompt = "本副结束"
    elif state.target:
        prompt = f"{state.leader + 1}号出了{state.target.label()}，可压牌或过牌"
    else:
        prompt = "自由领出"
    level = RANKS[state.level]
    prompt = f"打{level}，♥{level}可配牌。{prompt}。"
    if state.resisted:
        prompt += "本副抗贡。"
    for e in state.tribute:
        prompt += (f"{e.giver + 1}号向{e.receiver + 1}号进{FACES[e.card]}，"
                   f"还{FACES[e.returned]}。")
    return dict(hand=show(state.hands[seat]), counts=list(map(len, state.hands)),
                history=[dict(seat=i, **_move(m)) for i, m in state.history],
                roles=roles, prompt=prompt)


def actions(state):
    return [_move(m) for m in state.actions()]


def play(state, index):
    return state.play(index)


def choose(state, profile):
    return policy.choose(state.observe(), profile)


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
    if (type(data) is not dict or set(data) != {"rules", "version", "model"}
            or data["rules"] != RULES or type(data["model"]) is not dict):
        raise ValueError("策略快照格式或规则无效")
    encoded = json.dumps(data["model"], ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != data["version"]:
        raise ValueError("策略快照摘要不匹配")
    # Standalone releases carry the V2 engine only.
    from evolution.gd_policy import validate
    validate(data["model"])
    return data


def choose_champion(state, model):
    from evolution.gd_policy import choose
    return choose(state.observe(), model)


def analyze(state, objective, include=None):
    return policy.analyze(state.observe(), objective, include)


def result(state):
    scores = state.scores
    team = state.order[0] % 2
    order = "、".join(f"{s + 1}号" for s in state.order)
    outcome = "过 A 获胜" if state.passed_ace else f"下副打{RANKS[state.next_levels[team]]}"
    return dict(scores=list(scores),
                summary=f"头游至末游依次为{order}。{'甲乙'[team]}队得{state.steps}级分，{outcome}。")


def lessons():
    return practice.lessons()


def grade(lesson_id, index):
    return practice.grade(lesson_id, index)
