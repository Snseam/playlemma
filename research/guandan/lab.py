"""Standalone GD108-v1 lab. No web instance, opponent weights or model server."""
import argparse
from functools import cache

from engines.guandan import policy, review, structure, tempo
from engines.guandan.endgame import unseen
from projects.guandan.cards import RANKS, show
from projects.guandan.game import deal
from research.guandan.guard import Guard

PLAYERS = {"V1": lambda o: policy.choose(o, "fast"), "V2": policy.choose,
           "V2safe": Guard(policy.choose), "V3": lambda o: structure.prior()(o),
           "V4": structure.choose, "V5": tempo.choose}
EXTERNAL = ("AI7", "DanZero", "DanLM", "DanZerosafe", "DanLMsafe")


@cache
def player(name):
    if name in PLAYERS:
        return PLAYERS[name]
    if name not in EXTERNAL:
        raise ValueError("未知研究策略")
    if name.endswith("safe"):
        return Guard(player(name.removesuffix("safe")))
    # Loading is explicit, local and lazy. No downloads or training here.
    from benchmarks.guandan.frontier import external
    try:
        return getattr(external, name)()
    except (ImportError, FileNotFoundError) as error:
        raise ValueError(f"{name} 需要已核验的本地文件和推理环境，"
                         "详见 benchmarks/guandan/frontier/README.md") from error


def describe(move):
    return (move.label() + "  " + " ".join(show(move.cards))).rstrip()


def prior_turn(seed, level, step, teams=("V2", "V2")):
    """Rebuild a position; only each actor's own observation reaches a player."""
    state = deal(seed, level)
    if step < 1:
        raise ValueError("手数从 1 开始")
    for _ in range(step - 1):
        if state.turn is None:
            break
        obs = state.observe()
        state = state.play(player(teams[obs.seat % 2])(obs))
    if state.turn is None:
        raise ValueError("这手之前牌局已结束")
    return state.observe()


def present(obs):
    text = (f"第 {len(obs.history)+1} 手 · 打 {RANKS[obs.level]} · {obs.seat+1} 号 · "
            f"余牌 {list(obs.counts)}")
    print(text)
    print("手牌", *show(obs.hand))
    if obs.order:
        print("已走", *(i+1 for i in obs.order))
    if obs.target:
        print(f"跟 {obs.leader+1} 号的", describe(obs.target))
    else:
        print("自由领出")
    if obs.order and sum(obs.counts) <= 14:
        print("扣除手牌与公开历史后的未见牌", *show(unseen(obs)))


def explain(obs, version):
    report = review.analyze(obs, version)
    print(report["method"], "·", report["note"])
    print("推荐", report["choice"], describe(obs.moves[report["choice"]]))
    for action in report["actions"]:
        i = action["index"]
        if len(obs.moves) <= 15 or i == report["choice"]:
            print(" ", i, describe(obs.moves[i]), action["reason"])
    return report["choice"]


def inspect_position(obs):
    present(obs)
    print("V2", describe(obs.moves[policy.choose(obs)]))
    for version in ("V4", "V5"):
        explain(obs, version)
    if obs.order == (obs.seat ^ 2,) and sum(obs.counts) <= 7:
        from research.guandan.mixed import solve
        for name, average in (("最坏分配", False), ("假设实体牌均匀分配", True)):
            result = solve(obs, average=average)
            if result:
                print(f"{name} · 允许本人随机化，对手知分牌并最优应对 · 级分 {result.value}")
                print("首着分布", *(f"{i} 号动作 {p}" for i, p in enumerate(result.probabilities) if p))
            else:
                print(name, "在搜索预算内没有得到证明。")


def human(obs):
    present(obs)
    print("输入动作编号，或按 m 查看下一页、按 h 查看 V5 建议、按 q 退出。")
    start = 0
    while True:
        if start is not None:
            for i in range(start, min(start + 12, len(obs.moves))):
                print(i, describe(obs.moves[i]))
            print("合法动作共", len(obs.moves), "种")
            page = (start + 12) if start + 12 < len(obs.moves) else 0
            start = None
        try:
            text = input("> ").strip()
        except EOFError:
            return None
        if text == "q":
            return None
        if text == "m":
            start = page
        elif text == "h":
            explain(obs, "V5")
        elif text.isascii() and text.isdigit() and len(text) < 10 and int(text) < len(obs.moves):
            return int(text)
        else:
            print("请输入有效编号或命令。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=84760086)
    p.add_argument("--level", type=int, choices=range(2, 15), default=9)
    p.add_argument("--teams", choices=tuple(PLAYERS) + EXTERNAL, nargs=2)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--step", type=int, help="复盘指定手数，默认使用 V2 自对弈牌谱")
    mode.add_argument("--human", type=int, choices=range(1, 5))
    p.add_argument("--moves", action="store_true")
    args = p.parse_args()
    teams = args.teams or (("V2", "V2") if args.step is not None else ("V5", "V4"))
    if any(t.startswith("DanLM") for t in teams):
        print("DanLM 仅用于本地非商业评估，见上游许可证第 10 节。")
    try:
        players = tuple(player(t) for t in teams)
    except ValueError as exc:
        p.error(str(exc))
    if args.step is not None:
        try:
            inspect_position(prior_turn(args.seed, args.level, args.step, teams))
        except ValueError as exc:
            p.error(str(exc))
        return
    state = deal(args.seed, args.level)
    print(f"打 {RANKS[args.level]}，甲队 {teams[0]}，乙队 {teams[1]}。")
    while state.turn is not None:
        obs = state.observe()
        if obs.seat + 1 == args.human:
            index = human(obs)
            if index is None:
                return
        else:
            index = players[obs.seat % 2](obs)
        if args.moves or args.human:
            print(f"{len(obs.history)+1}. {obs.seat+1} 号", describe(obs.moves[index]))
        state = state.play(index)
    print("名次", *(i+1 for i in state.order), "甲队净级分", state.scores[0])


if __name__ == "__main__":
    main()
