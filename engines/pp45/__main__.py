"""Compare all three goals on the same public, reachable teaching position."""
from . import solve
from .objectives import OBJECTIVES
from pp45.endings import bomb_case
from pp45.engine import show
from pp45.player import View, label


def main():
    v = View.from_state(bomb_case())
    print(f"第一课　手牌 {show(v.hand)}，对手剩一张。相容的未见实体牌等权。")
    for goal in OBJECTIVES:
        report = solve(v, goal)
        choice = next(x for x in report.actions if x.index == report.choice)
        print(f"{goal:8}  {label(choice.move)}　先出完概率 {choice.win}　"
              f"期望新增净分 {choice.net}　目标值 {choice.utility}")


if __name__ == "__main__":
    main()
