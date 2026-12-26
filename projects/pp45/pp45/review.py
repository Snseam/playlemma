"""Replay a match, inspect a single public decision or reproduce the bomb exercise."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .belief import answer_rates
from .endings import bomb_case, values_for
from .engine import deal, remove, show
from .features import min_leads
from .forecast import estimates
from .player import View, label, position


def explain(s, choice=None, top=6):
    """Display comparisons computed from the public history and the mover's cards."""
    v = View.from_state(s)
    print(position(v, "v0").splitlines()[0])
    if len(v.actions) == 1:
        print("唯一合法动作", label(v.actions[0]))
        return
    note, values = estimates(v)
    count, rates = answer_rates(v.hand, v.opp_n, v.history, v.seat, v.actions, limit=96)
    if v.opp_n == 1 and len(v.hand) <= 8:
        possible, _ = values_for(s)
        print("符合记录的未见候选牌，重复代表多张实体牌", show(tuple(h[0] for h in possible)))
    print(note, "｜ 回压牌样本", count, "｜ * 表示实战选择")
    print("编号    新增净分    可回压    余手    动作")
    order = sorted(range(len(v.actions)), key=lambda i: -values.get(v.actions[i], 0))
    for rank, i in enumerate(order):
        if rank >= top and i != choice:
            continue
        m = v.actions[i]
        ev = f"{values[m]:+.4f}" if m in values else "?"
        answer = f"{rates[m]:.1%}" if m in rates else "?"
        print(f"{'*' if i == choice else ' '}{i:<4} {ev:>9} {answer:>9} "
              f"{min_leads(remove(v.hand, m.cards)):>6}    {label(m)}")
    print("推演得分依赖续打假设，回压比例不代表败率。")


def replay(g, ply, top):
    print("牌局", g["seed"], "｜ 座位 0 和 1", *g["players"], "｜ 先手", g["first"])
    if ply and not 1 <= ply <= len(g["moves"]):
        raise ValueError(f"手次范围 1 至 {len(g['moves'])}")
    s = deal(g["seed"])
    for n, step in enumerate(g["moves"], 1):
        choice = step["choice"]
        action = s.actions()[choice]
        if (step["seat"], step["move"]) != (s.turn, label(action)):
            raise ValueError(f"与牌谱不符，手次 {n}")
        if ply == n:
            print(f"第 {n} 手，座位 {s.turn}，按 v2 复算")
            explain(s, choice, top)
            return
        source = "裁判" if step["source"] == "forced" else "模型"
        print(f"{n:>2}.  座位 {s.turn}   {source}   {label(action)}")
        s = s.play(action)
    if list(s.scores) != g["scores"]:
        raise ValueError("结算不符")
    print("出完者", s.winner, "｜ 有效炸弹", s.bombs, "｜ 净得分", s.scores)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, nargs="?", help="Without a directory show the bomb exercise")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--leg", type=int, choices=[1, 2], help="1 original seats, 2 reversed seats")
    ap.add_argument("--ply", type=int, help="1-based action number, counting forced passes")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args()
    if args.top <= 0 or args.ply is not None and args.ply <= 0:
        ap.error("--top and --ply must be positive")
    if args.directory is None:
        if any(i is not None for i in (args.seed, args.leg, args.ply)):
            ap.error("A saved experiment directory is required for replay")
        explain(bomb_case(), top=args.top)
        return
    games = json.loads((args.directory / "games.json").read_text())
    pair = [g for g in games if g["seed"] == args.seed]
    if len(pair) != 2:
        ap.error("Select a --seed with two saved games in this directory")
    for leg, g in enumerate(pair, 1):
        if args.leg is None or args.leg == leg:
            replay(g, args.ply, args.top)


if __name__ == "__main__":
    main()
