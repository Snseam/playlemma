"""Build an offline, single-file viewer from the original model inputs and games."""
from functools import lru_cache
from pathlib import Path
import json
import re

from .audit import _read, _require
from .engine import deal, show
from .player import label

RUNS = {"holdout": "主验证", "replication": "Luna 复验", "transfer": "跨模型验证", "league": "同用 v2",
        "rollout": "v2 对 v1", "improvement": "v1 对 v0", "tiers": "原版对战"}


@lru_cache(maxsize=400)
def _evidence(path):
    r = _read(path)
    rows = re.split(r"(?m)^题\d+ ", r["prompt"])[1:]
    _require(len(rows) == len(r["actions"]), "Unexpected prompt format")
    return rows, r["actions"]


def view_game(root, record):
    s = deal(record["seed"])
    steps = []
    for step in record["moves"]:
        actions = s.actions()
        chosen = step["choice"]
        move = actions[chosen]
        _require(label(move) == step["move"] and step["seat"] == s.turn, "Game mismatch")
        if step["source"] == "forced":
            _require(len(actions) == 1, "Not actually forced")
            note = "唯一合法动作"
            cells = [[label(move)]]
        else:
            rows, answers = _evidence(root / "calls" / (step["source"] + ".json"))
            row = step["row"]
            _require(answers[row] == chosen, "Response mismatch")
            lines = rows[row].splitlines()
            note = lines[1].split(" 估分靠前")[0] if len(lines) > 2 else "只提供合法动作"
            cells = []
            for i, token in enumerate(lines[-1].split()):
                number, data = token.split("=", 1)
                cell = data.split("/")
                _require(number == str(i) and label(actions[i]) == cell[0], "Action mismatch")
                cells.append(cell)
            _require(len(cells) == len(actions), "Missing actions")
        steps.append(dict(p=s.turn, hands=[show(h) for h in s.hands], a=chosen,
                          cards=show(move.cards), target=label(s.target) if s.target else "",
                          bombs=s.bombs, note=note, cells=cells))
        s = s.play(move)
    _require(list(s.scores) == record["scores"], "Score mismatch")
    return {**{k: record[k] for k in ("seed", "players", "winner", "scores", "bombs", "left")},
            "steps": steps}


def build(base):
    data = {}
    for name, title in RUNS.items():
        folder = base / "experiments" / name
        records = _read(folder / "games.json")
        data[name] = dict(title=title, games=[view_game(folder, r) for r in records],
                          summary=_read(folder / "summary.json")["summary"])
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = (base / "pp45" / "viewer.html").read_text()
    html = template.replace("__EXPERIMENTS__", content.replace("<", r"\u003c"))
    out = base / "reports" / "replay.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(out, sum(len(v["games"]) for v in data.values()), "games")


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent)
