"""Single JSON boundary for the three-seat DDZ54 game."""
import hashlib
import json
from pathlib import Path

from academy.doudizhu.lessons import grade, lessons
from engines.doudizhu import coaching, endplay
from engines.doudizhu.player import OBJECTIVES, PROFILES, choose as select
from projects.doudizhu.rules import VERSION, State, cards, deal, settle

__all__ = ("info", "new_game", "turn", "view", "actions", "play", "choose", "analyze",
           "result", "lessons", "grade", "read_champion", "validate_champion", "choose_champion")


def info() -> dict:
    return {
        "id": "doudizhu", "name": "斗地主", "rules": VERSION, "seats": 3,
        "profiles": list(PROFILES), "objectives": list(OBJECTIVES),
        "profile_names": {"standard": "V4.1 蒸馏与残局", "fast": "V1 牌型优先"},
        "description": "三人一副牌，无癞子。递增叫分，公开三张底牌，两个农民合作对抗地主。",
    }


def new_game(seed: int) -> State:
    return deal(seed)


def turn(state: State) -> int | None:
    return state.turn


def _display(move) -> dict:
    ranks = cards(move.cards)
    return {"label": " ".join([move.label, *ranks]), "cards": ranks}


def view(state: State, seat: int) -> dict:
    if type(seat) is not int or seat not in range(3):
        raise ValueError("座位编号无效")
    if state.landlord is None:
        roles = ["待定"] * 3
        if state.bidder is not None:
            roles[state.bidder] = f"暂叫 {state.bid} 分"
    else:
        roles = ["地主" if i == state.landlord else "农民" for i in range(3)]
    if state.turn is None:
        prompt = settle(state)["summary"]
    elif state.landlord is None:
        prompt = f"每人一次叫分，当前最高 {state.bid} 分。可不叫或加叫，3 分直接成为地主。"
    else:
        target = state.target
        prompt = (f"底分 {state.bid}，" + ("自由领出，不能过牌。" if target is None else
                  f"上手是{roles[state.leader]}出的{target.label} {' '.join(cards(target.cards))}。可压过或过牌。"))
    return {
        "hand": cards(state.hands[seat]), "counts": list(map(len, state.hands)),
        "roles": roles, "prompt": prompt, "public_cards": cards(state.public_cards),
        "history": [{"seat": who, **_display(move)} for who, move in state.history],
    }


def actions(state: State) -> list[dict]:
    return [_display(move) for move in state.actions()]


def play(state: State, index: int) -> State:
    return state.step(index)


def choose(state: State, profile: str) -> int:
    if profile not in PROFILES:
        raise ValueError("未知策略")
    actor = state.actor()
    return endplay.choose(actor) if profile == "standard" else select(actor, PROFILES[profile])


def analyze(state: State, objective: str, include: int | None = None) -> dict:
    actor = state.actor()
    if include is not None and (type(include) is not int or not 0 <= include < len(actor.actions)):
        raise ValueError("待分析的动作编号无效")
    bounds = endplay.bounded(actor) if objective == "win" else None
    if bounds and bounds["closed"]:
        return endplay.explain(actor, bounds)
    return coaching.analyze(actor, objective)


def result(state: State) -> dict:
    return settle(state)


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
            or data["rules"] != VERSION or type(data["model"]) is not dict):
        raise ValueError("策略快照格式或规则无效")
    encoded = json.dumps(data["model"], ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != data["version"]:
        raise ValueError("策略快照摘要不匹配")
    from evolution.ddz_policy import validate
    validate(data["model"])
    return data


def choose_champion(state: State, model: dict) -> int:
    from evolution.ddz_policy import choose
    return choose(state.actor(), model)
