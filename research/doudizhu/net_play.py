"""Play a certified continuation offline, without model files or access to private opponent hands."""
import argparse
from fractions import Fraction
import json
from secrets import randbelow

from projects.doudizhu.rules import cards, settle
from research.doudizhu.coalition import Public
from research.doudizhu.equilibria import decode
from research.doudizhu.four_cards import eligible, solve as solve_four
from research.doudizhu.net_archive import LOG
from research.doudizhu.net_cases import cases
from research.doudizhu.net_equilibrium import NetGame
from research.doudizhu.net_lesson import position
from research.doudizhu.strategy import draw


class NetContinuation:
    """One secret independent plan draw per side, shared only by teammates."""

    def __init__(self, public, record=None, random_below=randbelow):
        game = NetGame(public)
        if record is None and eligible(public):
            self.value, mixture = solve_four(public,game)
        elif record is None:
            self.value, mixture, _ = game.solve()
        else:
            self.value, mixture = Fraction(record["landlord_net"]), decode(record)
        if game.bounds(*mixture) != (self.value,self.value):
            raise ValueError("uncertified plan")
        self.local = tuple((team,draw(dist,random_below))
                           for team,dist in zip(game.decisions,mixture,strict=True))

    def choose(self, view):
        if len(view.actions)==1:
            return 0
        table, plan = self.local[int(view.seat != view.landlord)]
        return plan[table[view]]


def start(seed=None, random_below=randbelow):
    if seed is None:
        state = position()
        return state, NetContinuation(Public.observe(state.actor()), random_below=random_below)
    for case, record in zip(cases(),map(json.loads,LOG.read_bytes().splitlines()),strict=True):
        if case[0] == seed and (record["seed"],record["side"],record["step"]) == case[:3]:
            public = case[-1]
            strategy = NetContinuation(public,record,random_below)
            worlds = list(public.deals())
            total = sum(w for _,w in worlds)
            ticket = random_below(total)
            for state, weight in worlds:
                ticket -= weight
                if ticket < 0:
                    return state, strategy
    raise ValueError("请使用 net_equilibria.jsonl 中的局面编号")


def label(m):
    return " ".join([m.label,*cards(m.cards)])


def play(seed=None, seat=1, auto=False):
    state, strategy = start(seed)
    public = Public.observe(state.actor())
    pool, reserved = public.pool()
    print(f"地主座位 {public.landlord}，底分 {public.bid}，公开底牌", *cards(public.bottom))
    print("剩余牌池", *cards(pool), "地主至少留有", *(cards(reserved) or ["无指定牌"]))
    print("按实体牌重分的地主均衡净分", strategy.value)
    print("最近四手", "，".join(f"座位 {s} {label(m)}" for s,m in public.history[-4:]))
    while state.turn is not None:
        v = state.actor()
        action = strategy.choose(v)
        if not auto and v.seat == seat:
            print("手牌", *cards(v.hand), "各家余牌", *v.counts)
            print("  ".join(f"{i} {label(m)}" for i,m in enumerate(v.actions)))
            while True:
                entry = input("输入动作号，? 看建议，h 看历史，q 退出 > ").strip()
                if entry == "q":
                    return
                if entry == "?":
                    print("均衡计划建议", action, label(v.actions[action]))
                elif entry == "h":
                    print("，".join(f"座位 {s} {label(m)}" for s,m in v.history))
                elif entry.isdecimal() and len(entry)<=4 and int(entry)<len(v.actions):
                    action = int(entry)
                    break
        print(f"座位 {v.seat}",label(v.actions[action]))
        state = state.step(action)
    print(settle(state)["summary"])
    return settle(state)["scores"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=int,help="archive seed, omit for the A vs rocket lesson")
    parser.add_argument("--seat",type=int,choices=(0,1,2),default=1)
    parser.add_argument("--auto",action="store_true")
    args = parser.parse_args()
    play(args.case,args.seat,args.auto)
