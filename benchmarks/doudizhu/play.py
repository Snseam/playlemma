"""Local DDZ54 play with V6. Reads verified weights only, never installs or downloads."""
import argparse
import secrets

from adapters import doudizhu as api
from benchmarks.doudizhu import rerank
from research.doudizhu.coalition import Public
from research.doudizhu.strategy import Continuation


def game(seed, seat, auto, equilibrium=False):
    state = api.new_game(seed)
    shown = 0
    plan = Continuation() if equilibrium else None
    while (actor := api.turn(state)) is not None:
        public = api.view(state, seat)
        v = state.actor()
        if plan and v.landlord is not None and sum(v.counts) <= 6 and not plan.stopped and plan.plans is None:
            plan.observe(Public.observe(v))
            if plan.value is not None:
                print(f"已启用合作残局策略。按公开余牌重新等权分配，地主均衡胜率为 {plan.value}。")
            elif plan.stopped:
                print("残局超过求解预算，继续使用 V6。")
        answer = plan.choose(v) if plan else None
        if public["public_cards"] and not shown:
            print("底牌", *public["public_cards"], "座位角色", *public["roles"])
            shown = 1
        if actor == seat and not auto:
            print("自己的手牌", *public["hand"], "各家余牌", *public["counts"])
            print(public["prompt"])
            actions = api.actions(state)
            print("  ".join(f"{i} {a['label']}" for i, a in enumerate(actions)))
            while True:
                text = input("输入动作编号，? 查看 V6 建议，q 退出 > ").strip()
                if text == "q":
                    return
                if text == "?":
                    suggested = rerank.choose(v) if answer is None else answer
                    print("V6" if answer is None else "合作残局", suggested, actions[suggested]["label"])
                elif text.isdecimal() and len(text) <= 5 and int(text) < len(actions):
                    index = int(text)
                    break
        else:
            index = rerank.choose(v) if answer is None else answer
        print(f"座位 {actor}", api.actions(state)[index]["label"])
        state = api.play(state, index)
    print(api.result(state)["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seat", type=int, choices=range(3), default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--equilibrium", action="store_true", help="try public five- and six-card team equilibria")
    args = parser.parse_args()
    game(args.seed if args.seed is not None else secrets.randbits(62), args.seat, args.auto, args.equilibrium)
