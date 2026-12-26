"""The only outbound path. One fresh, tool-free Codex turn per independent batch."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import time

from .engine import Hand, Move, State, show

NAMES = dict(single="单", pair="对", triple="三带", straight="顺", pairs="连对",
             plane="飞机", four="四带", bomb="炸", **{"pass": "过"})


@dataclass(frozen=True, slots=True)
class View:
    hand: Hand
    opp_n: int
    seat: int
    target: Move | None
    bombs: tuple[int, int]
    history: tuple[tuple[int, Move], ...]
    actions: tuple[Move, ...]

    @classmethod
    def from_state(cls, s: State):
        p = s.turn
        return cls(s.hands[p], len(s.hands[1-p]), p, s.target,
                   (s.bombs[p], s.bombs[1-p]), s.history, s.actions())


def label(m: Move) -> str:
    body = f"主{show((m.rank,))}" if m.kind in ("plane", "triple", "four") else ""
    return NAMES[m.kind] + show(m.cards) + body


def position(v: View, version: str) -> str:
    hist = " ".join(("我" if p == v.seat else "敌") + label(m) for p, m in v.history)
    target = "自由领出" if v.target is None else "须压" + label(v.target)
    head = (f"我{show(v.hand)} 敌余{v.opp_n} {target} 已生效炸数(我,敌){v.bombs} "
            f"公开经过[{hist or '开局'}]")
    if version == "v0":
        detail = " ".join(f"{i}={label(m)}" for i, m in enumerate(v.actions))
    else:
        from .features import annotated
        detail = annotated(v, version)
    return head + "\n" + detail


RULES = """你担任PP双人跑得快牌手。每题是独立牌局，互不共享信息。只从该题的完整合法动作表中选一个编号。不要用任何工具或读文件，不要输出推理过程。
目标为最大化本局期望净得分。先出完胜，输家剩几张就给几分，剩15张给30分。每个有效炸弹另收对方10分，即使出炸者输了也收到；被更大炸盖住的炸弹无效，四带不算炸。最后一手直接结束。
牌堆3456789TJQ各4张，K三张，A及2各一张，T是10，2最大。各15张，余15张不入局。能管必管，不能管才过，过后对方自由领。对手报单时我若出单必须用最大牌。炸可拆。普通同型等长比主体，炸压普通牌。顺至少5张、连对至少2对，三带二、飞机每组带二、四带三，末手可三不带、三带一、四带二、飞机少带。动作表已处理规则，实际手牌顺序不重要。"""


def prompt_for(views: list[View], version: str) -> str:
    extra = ""
    if version != "v0":
        from .features import advice
        extra = advice(version)
    rows = [f"题{i} {position(v, version)}" for i, v in enumerate(views)]
    return (RULES + "\n" + extra + "\n按题号顺序逐一返回整数编号，actions长度必须为"
            + str(len(views)) + "。\n" + "\n".join(rows))


def check_answer(answer: dict, sizes: list[int]) -> list[int]:
    if not isinstance(answer, dict) or set(answer) != {"actions"}:
        raise ValueError("expected actions only")
    ids = answer["actions"]
    if not isinstance(ids, list) or len(ids) != len(sizes):
        raise ValueError("unexpected action count")
    if any(type(i) is not int or not 0 <= i < n for i, n in zip(ids, sizes)):
        raise ValueError("choice outside its own legal list")
    return ids


def invoke(model: str, effort: str, prompt: str, sizes: list[int], timeout=120) -> dict:
    schema = {"type": "object", "properties": {"actions": {
        "type": "array", "items": {"type": "integer"}, "minItems": len(sizes),
        "maxItems": len(sizes)}}, "required": ["actions"], "additionalProperties": False}
    start = time.monotonic()
    with TemporaryDirectory(prefix="pp45-seat-") as d:
        path = Path(d, "answer-schema.json")
        path.write_text(json.dumps(schema))
        cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config",
               "--skip-git-repo-check", "--cd", d, "--sandbox", "read-only",
               "--json", "--model", model, "--output-schema", str(path),
               "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
               "-c", f'model_reasoning_effort="{effort}"']
        for feature in ("apps", "plugins", "shell_tool", "multi_agent", "js_repl",
                        "browser_use", "computer_use", "in_app_browser", "unified_exec"):
            cmd.extend(["--disable", feature])
        cmd.append("-")
        result = subprocess.run(cmd, cwd=d, input=prompt, text=True,
                                capture_output=True, timeout=timeout)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if result.returncode or not events or events[-1]["type"] != "turn.completed":
        err = [e.get("message", e.get("error")) for e in events if "error" in e or e.get("type") == "error"]
        raise RuntimeError(f"Codex failed ({result.returncode}): {str(err)[-300:] or 'no response'}")
    texts = []
    for e in events:
        item = e.get("item", {})
        if item and item.get("type") not in {"agent_message", "reasoning"}:
            raise RuntimeError("Tool or other unexpected item, rejected: " + str(item.get("type")))
        if e["type"] == "item.completed" and item.get("type") == "agent_message":
            texts.append(item["text"])
    if len(texts) != 1:
        raise ValueError("Expected one structured message")
    ids = check_answer(json.loads(texts[0]), sizes)
    return {"actions": ids, "raw": texts[0], "thread": events[0].get("thread_id"),
            "usage": events[-1].get("usage", {}), "seconds": round(time.monotonic() - start, 2)}
