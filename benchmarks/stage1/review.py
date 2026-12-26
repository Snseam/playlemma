"""Offline review of two PP45 lessons and the frozen V12 deep vs K48 games.

Run at the root of PlayLemma after make build, using Python 3.12 and NumPy.
Print a Markdown report to stdout. No matches are added to the training set.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

if not __debug__:
    raise RuntimeError("Run without -O to keep the integrity checks enabled.")
for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
root = Path.cwd()
project = root / "projects/pp45"
if not (project / "SHA256SUMS.json").is_file():
    sys.exit("请进入 playlemma 仓库根目录执行。")
sys.path.insert(0, str(root / "arena"))
from pp45_match import PLAYERS, player
from pp45.engine import deal, show
from pp45.player import View, label
from pp45.endings import bomb_case, values_for
from v11.ending import choose as solve_one
from engines.pp45 import solve
from compact.nine import finish

ledger = json.loads((project / "SHA256SUMS.json").read_text())
base = project / "v12_data/paired-k48"
totals, phases = Counter(), defaultdict(Counter)
examples, seen = [], set()
print("# PP45 复核明细")
print("\n数据取自 PlayLemma 的 V12 deep 对 Kuapao K48 附加赛 A/B 批。每副牌与先手固定，两名玩家交换座位。按存档动作重放并核验胜负、净分和手牌数量。没有重新运行外部 K48 对手。")
print("\n## 一、按整副牌汇总\n")
print("| 批次 | 副数 | 局数 | deep 先走完 | 胜率 | deep 总净分 | 场均净分 | 先走完却净负 | 对手先出完且 deep 得正分¹ |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
def display(name, x):
    n = x['games']
    print(f"| {name} | {n//2:,} | {n:,} | {x['wins']:,} | {x['wins']/n:.3%} | {x['net']:+,} | {x['net']/n:+.4f} | {x['won_negative']} | {x['lost_positive']} |")

for batch in ("A","B"):
    stats = Counter()
    file = base / f"K48-{batch}" / "games.jsonl"
    assert sha256(file.read_bytes()).hexdigest() == ledger[file.relative_to(project).as_posix()]
    with file.open() as stream:
        for raw in stream:
            a,b = json.loads(raw)["games"]
            assert a["seed"] == b["seed"] and a["first"] == b["first"]
            assert (a["seat"], b["seat"]) == (0,1) and a["seed"] not in seen
            seen.add(a["seed"])
            diff = next((k for k,(x,y) in enumerate(zip(a["steps"], b["steps"]),1) if x != y),None)
            if diff is None:
                assert a["steps"] == b["steps"]
            group = "整副无分歧" if not diff else "第 1 手" if diff==1 else "第 2 至 5 手" if diff<=5 else "第 6 手及以后"
            phases[group].update(deals=1,net=a["score"]+b["score"])
            for g in (a,b):
                seat = g["seat"]
                s = deal(g["seed"])
                assert s.turn == g["first"]
                for ply,idx in enumerate(g["steps"],1):
                    moves = s.actions()
                    assert s.winner is None and 0 <= idx < len(moves)
                    if s.turn == seat and len(s.hands[1-seat]) == 1 and 2 <= len(s.hands[seat]) <= 8 and len(moves)>1:
                        v = View.from_state(s)
                        _, values = values_for(s)
                        best = max(values.values())
                        gap = best - values[moves[idx]]
                        report = solve(v, "net")
                        assert report.exact and values[moves[report.choice]] == best
                        assert {m.move for m in report.actions if m.index in report.best_indices} == {a for a, x in values.items() if x == best}
                        direct = finish(v,True) is not None
                        stats.update(decisions=1, gap=int(gap>1e-9), early=int(direct),early_gap=int(direct and gap>1e-9))
                        if gap>1e-9:
                            assert player("deep")(v) == idx
                            assert values[moves[solve_one(v,0.)]] == best
                            examples.append((g['seed'],ply,show(v.hand),label(moves[idx]),label(max(values,key=values.get)),gap))
                    s = s.play(moves[idx])
                assert s.winner == g["winner"] and s.scores[seat] == g["score"]
                assert list(s.bombs)==g["bombs"] and list(map(len,s.hands))==g["left"]
                won = s.winner == seat
                score = s.scores[seat]
                stats.update(games=1, wins=int(won), net=score, won_negative=int(won and score<0),
                             lost_positive=int(not won and score>0),starter=int(s.winner==g['first']))
    display(batch,stats)
    totals.update(stats)
display("合计",totals)
print("\n¹ 末两列分别统计 deep 先出完却净亏分和对手先出完却净亏分的局数，零分不计。")
n = totals["games"]
flip = totals['won_negative']+totals['lost_positive']
print(f"\n共 {flip} 局先出完者净分为负，占 {flip/n:.2%}。这批对局里先手方先出完 {totals['starter']:,} 次，占 {totals['starter']/n:.2%}，只描述这两种策略。")
print("\n## 二、同一副牌的两局从哪一手开始不同\n")
print("| 首次出牌分歧 | 副数 | deep 总净分 |")
print("|---|---:|---:|")
for name in ("第 1 手","第 2 至 5 手","第 6 手及以后","整副无分歧"):
    r=phases[name]
    print(f"| {name} | {r['deals']:,} | {r['net']:+,} |")
assert sum(r['net'] for r in phases.values())==totals['net']
assert len(seen)*2==n and n==12288
print("\n统计包括强制过牌。第一手不同的组也可能在后续多次做出不同选择。这个分组用于选实验方向，不能估计只换第一手的因果效果。")
print("\n## 三、与报单净分精算器比较\n")
print(f"对方只剩 1 张、deep 手中有 2 至 8 张、合法动作至少两个的决策共 {totals['decisions']:,} 次。其中 {totals['decisions']-totals['gap']:,} 次为最高期望净分动作之一。收尾捷径命中 {totals['early']} 次，其中偏离净分最优 {totals['early_gap']} 次。逐局代入新 net 入口后，全部主目标最优集合与历史精算器相符。")
print("\n假设符合公开历史的每张未见实体牌等权，并对首个动作之后的决策按净分最优化。差值为这一假设下的最优期望净分减所选动作的期望净分。它不包含对手历史选择偏好，也不代表实际损失。\n")
print("| 种子 | 手次 | deep 手牌 | 存档动作 | 一种净分最优动作 | 期望净分差 |")
print("|---|---:|---|---|---|---:|")
for seed,ply,hand,actual,best,gap in examples:
    print(f"| {seed} | {ply} | {hand} | {actual} | {best} | {gap:.4f} |")
print("\n## 四、两道教学题的现场选牌\n")
case = bomb_case()
p = View.from_state(case)
q = View.from_state(deal(131173008))
assert show(p.hand) == "3457777" and show(q.hand) == "44777889JJQQKK2"
print("| 玩家 | 第一课 · 构造报单题 | 第二课 · 第 131173008 副开局 |")
print("|---|---|---|")
for name in PLAYERS:
    actor = player(name)
    print(f"| {name} | {label(p.actions[actor(p)])} | {label(q.actions[actor(q)])} |")
_, values=values_for(case)
print(f"\n第一课的净分精算首选为 {label(max(values,key=values.get))}，新增期望净分 {max(values.values()):+.4f}。V12 deep 先调用收尾判断，返回 {label(p.actions[finish(p,True)])}。单独调用它在报单时使用的求解器，按其原有奖励参数返回 {label(p.actions[solve_one(p,3.)])}。")
print("\n第一课为人工构造的合法局面，不计入正式赛。各配置共用部分代码与模型，结果彼此相关。第二课是历史 V9 复盘，当前配置只补充各自的选牌。")
print("\n## 复算方法\n")
print("冻结数据来自 498668b。使用 Python 3.12、NumPy 2.3.5 和 clang++。依次运行 make verify、make build 和 python3 -B benchmarks/stage1/review.py。程序仅在终端输出 Markdown。")
