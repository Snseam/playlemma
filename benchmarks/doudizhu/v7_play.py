"""Interactive V7. Use the public bid123 network or the fixed league contract."""
import argparse
from copy import deepcopy
import secrets

from adapters import doudizhu as game
from benchmarks.doudizhu import v7
from benchmarks.doudizhu.v7_bid import BidPolicy

REASONS = {"finish": "直接出完", "locked_multiplier": "先翻倍再出完",
           "proof": "公开残局有保胜手", "network": "HyperDou-Net 排序",
           "auction": "HyperDou-Net 叫分", "win_advisor": "V8.1 胜率复核后改选"}


def decision(v, policy):
    index = policy.choose(v)
    return index, REASONS[policy.reason]


def human(v, policy, options):
    hint = None
    print("  ".join(f"{i} {a['label']}" for i, a in enumerate(options)))
    while True:
        entry = input("输入动作号，? 看建议，q 退出 > ").strip().lower()
        if entry == "q":
            return None
        if entry == "?":
            # Asking twice or deviating from a recommendation must not consume actor time.
            if hint is None:
                hint = decision(v, deepcopy(policy))
            index, reason = hint
            print(reason, index, options[index]["label"])
        elif entry.isdecimal() and len(entry) < 6 and int(entry) < len(v.actions):
            index = int(entry)
            policy.actor.choose(v, (index,))
            return index


def play(seed, seat=0, auto=False, fixed=False, factory=None):
    state = game.new_game(seed)
    if factory is None:
        factory = v7.Policy if fixed else BidPolicy
    policies = [factory() for _ in range(3)]
    revealed = False
    while (actor := game.turn(state)) is not None:
        v, options = state.actor(), game.actions(state)
        if v.landlord is not None and not revealed:
            public = game.view(state, seat)
            print("底牌", *public["public_cards"], "座位角色", *public["roles"])
            revealed = True
        if fixed and v.landlord is None:
            index = int(actor == seed % 3)
        elif not auto and actor == seat:
            public = game.view(state, seat)
            print("自己的手牌", *public["hand"], "各家余牌", *public["counts"])
            print(public["prompt"])
            index = human(v, policies[actor], options)
            if index is None:
                return
        else:
            index, _ = decision(v, policies[actor])
        print(f"座位 {actor}", options[index]["label"])
        state = game.play(state, index)
    result = game.result(state)
    print(result["summary"], result["scores"])
    return result


def main(fixed_policy=v7.Policy, auction_policy=BidPolicy, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seat", type=int, choices=range(3), default=0)
    parser.add_argument("--auto", action="store_true", help="run all three seats automatically")
    parser.add_argument("--fixed", action="store_true", help="seed modulo three bids one as in the tournament")
    cli = parser.parse_args()
    play(secrets.randbits(62) if cli.seed is None else cli.seed, cli.seat, cli.auto, cli.fixed,
         fixed_policy if cli.fixed else auction_policy)


if __name__ == "__main__":
    main()
