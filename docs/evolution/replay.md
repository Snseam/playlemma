# 历史复算　4,096 局能给多少独立证据

[总设计](README.md) · [独立验收](evaluation.md) · [接入样例](arena.md)

2026-12-27 只读复算，基于开发 A（`benchmarks/pp45_league/dev-a/games.jsonl`）和开发 B（`benchmarks/pp45_league/dev-b/games.jsonl`，两者可通过 `scripts/fetch_assets.py fetch --group pp45-league` 拉取）。每副含两个对手、旧版与开局改进版、两个座位。用原裁判按动作序号重放，核对行动、先手、结算、手牌余量和炸弹。没有重跑模型推理、训练或计时。这两批牌已公开用于开发，不具备正式晋级资格。

| 复算结果 | 数量 | 含义 |
|---|---:|---|
| 牌局记录 | 4,096 局、54,314 步 | 可逐手检查，含原版和候选 |
| 独立起手牌组合 | 512 副 | 同牌对手、换座和对照保留在一起，种子和忽略座位的起手牌均未重复 |
| 开局改选 | 18 副 | 新候选和原版实际选了不同的首手 |
| 配对净分改变 | 9 副 | 其余 503 副的净分差为零 |
| 配对胜局数改变 | 4 副 | 3 副多赢一局、1 副少赢一局 |

两位对手是 deep 和 Specialist。此次两个对手的**每副净分增量和胜率增量逐项相同**，不代表两个对手的原始战绩完全相同，也不能当成两次独立复现。对 deep 只看 18 副改选牌，场均净分增量为 +0.11111。还原到全部 512 副为 +0.003906，胜率增量为 +0.1953 个百分点。原始 [A 汇总](../../benchmarks/pp45_league/dev-a/summary.json) 和 [B 汇总](../../benchmarks/pp45_league/dev-b/summary.json) 的场均净分增量分别为 +0.011719 和 −0.003906。

另一项[第 13 轮开局诊断](../../benchmarks/pp45_league/round13/report.json)在 640 副里有 60 副两种首手不同，最终切换 10 副。按[逐副记录](../../benchmarks/pp45_league/round13/per-deal.json)重算，切换子集平均增加 0.8 分，全体平均增加 0.0125 分。原报告的全体 95% 区间为 [−0.008594, +0.037109]。该值来自固定后续策略的暗牌重抽，不能当作整局双基准赛成绩。前后两项实验不可合并。

### 一期判定的回归样例

- 把旧开发牌冒充新牌，必须在分区检查时拒绝。即使跳过这一步演练统计判定，A、B 对 deep 的净分检验量约为 1.013、0.991，胜率检验量约为 2.044、0.736，均未超过[示例协议](evaluation.md)的 600。
- 用完全相同的策略及随机流互换座位，每副胜率 0.5、净分 0。检验量均等于 1，不应晋级。构造持续获益的合成输入，验证同一个统计函数也能接受正例。合成输入不能用于宣布实战通过。
- 正式系统还需做故障注入。缺半副、回放顺序改变、策略访问跨局记忆、候选越权、持有相同回执重试、版本切换竞争，都要被相应程序拦截。下方脚本只验证牌谱与统计示例。

### 从仓库根目录复核

用 Python 3.12 运行下段代码，只依赖标准库和现有 PP45 纯 Python 裁判。真实系统应维护独立的验收实现。这里的断言便于核对设计依据。

```python
import json, math, sys
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean
sys.path.insert(0, "projects/pp45")
from pp45.engine import State, PASS, DECK, deal, legal, remove, show
from pp45.player import View

root = Path("benchmarks/pp45_league")
rows, seen, seeds, results = [], set(), set(), []
games = steps = 0
for batch, digest in [
    ("dev-a", "232e29732fee53377ff46e964d13004cf3b5446109a3a24bf46987c12572f9c3"),
    ("dev-b", "7115956b749d9f90e077c0a5bed54ee3d55df8a27eb6960dee9cc5ab0d6062e6"),
]:
    data = (root / batch / "games.jsonl").read_bytes()
    assert sha256(data).hexdigest() == digest
    for line in data.splitlines():
        r = json.loads(line)
        rows.append(r)
        start = deal(r["seed"])
        key = tuple(sorted(start.hands))
        assert key not in seen and r["seed"] not in seeds
        seen.add(key)
        seeds.add(r["seed"])
        out = {}
        for op in ("deep", "specialist"):
            for arm in ("control", "race"):
                pair = r["games"][op][arm]
                assert len(pair) == 2
                for seat, g in enumerate(pair):
                    s = start
                    assert (g["seed"], g["seat"], g["first"]) == (r["seed"], seat, s.turn)
                    changed = arm == "race" and s.turn == seat
                    assert g["steps"][0] == (r["opening"]["action"] if changed else r["base"])
                    for i in g["steps"]:
                        assert type(i) is int and 0 <= i < len(s.actions())
                        s = s.play(s.actions()[i])
                        steps += 1
                    assert (s.winner, s.scores[seat]) == (g["winner"], g["score"])
                    assert list(s.bombs) == g["bombs"] and list(map(len, s.hands)) == g["left"]
                    games += 1
                out[op, arm] = (mean(g["score"] for g in pair),
                                mean(g["winner"] == g["seat"] for g in pair))
            out[op] = tuple(x-y for x, y in zip(out[op, "race"], out[op, "control"]))
        assert out["deep"] == out["specialist"]
        results.append(out)

dn, dw = zip(*(r["deep"] for r in results))
changed = [i for i, r in enumerate(rows) if r["base"] != r["opening"]["action"]]
assert (games, steps, len(seen), len(changed)) == (4096, 54314, 512, 18)
assert (sum(x != 0 for x in dn), sum(x != 0 for x in dw)) == (9, 4)
print("PP45", games, steps, len(seen), len(changed), mean(dn), mean(dw),
      mean(dn[i] for i in changed))

historical = (root / "round13/per-deal.json").read_bytes()
report = json.loads((root / "round13/report.json").read_text())
assert sha256(historical).hexdigest() == report["detail_sha"]
records = json.loads(historical)
assert all(r["gated"] == (mean(r["holdout"]) if r["switch"] else 0) for r in records)
assert (len(records), sum("held" in r for r in records), sum(r["switch"] for r in records)) == (640,60,10)
print("R13", mean(r["gated"] for r in records if r["switch"]), mean(r["gated"] for r in records))

# 根据示例的当时视角枚举 18 选 3，检查每个隐含状态能否重放公开行动。
g = rows[16]["games"]["deep"]["control"][0]
s = deal(g["seed"])
for i in g["steps"][:11]:
    s = s.play(s.actions()[i])
v = View.from_state(s)
assert (show(v.hand), v.opp_n, v.seat) == ("8JJ", 3, 0)
assert [show(m.cards) for m in v.actions] == ["8","J","JJ"]
pool = remove(DECK, v.hand + tuple(c for _, m in v.history for c in m.cards))
def compatible(h):
    hands = tuple(tuple(sorted((v.hand if i == v.seat else h) +
                  tuple(c for p, m in v.history if p == i for c in m.cards))) for i in (0, 1))
    b = State(hands, v.history[0][0])
    for seat, move in v.history:
        if b.turn != seat or move not in b.actions():
            return False
        b = b.play(move)
    return View.from_state(b) == v
worlds = list(combinations(pool, 3))
valid = [h for h in worlds if compatible(h)]
def replies(hands):
    return [sum(legal(h, len(v.hand)-len(m.cards), m) != (PASS,) for h in hands)
            for m in v.actions]
assert (len(worlds), len(valid), replies(worlds), replies(valid)) == (816,560,[530,256,0],[274,0,0])
print("8JJ", len(worlds), len(valid), replies(worlds), replies(valid))

# 这里的样本和检验量很小，正式实现应在对数域做混合。
def evidence(xs, a, m):
    fractions = (.02,.05,.10,.20,.40,.60,.80,.95)
    assert xs and min(xs) >= a and m > a
    return mean(math.exp(sum(math.log1p(f*(x-m)/(m-a)) for x in xs)) for f in fractions)
for group in [results[:256], results[256:]]:
    values = [evidence([r["deep","race"][j] for r in group], a, m)
              for j, a, m in [(0,-60,0), (1,0,.5)]]
    assert max(values) < 600
    print("E", values)
assert evidence([.5]*500, 0, .5) == evidence([0]*500, -60, 0) == 1
assert min(evidence([1,.5]*35, 0, .5), evidence([2]*320, -60, 0)) > 600
```
