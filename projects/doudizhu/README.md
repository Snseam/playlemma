# 斗地主 · DDZ54-call-v1

三人无癞子叫分局。对局和教学使用 Python 3.12 标准库与原生 C++17 推理库。默认标准档为 **V9（`DDZ54-V9.0` 神经网络与贝叶斯信念/双明牌残局搜索）**，快速档为 **V9 神经网络快棋**；同时保留 V4.1/V1 历史基线用于复核对照。可从[服务适配器](../../adapters/doudizhu.py)开局，或先看[实战课](../../academy/doudizhu/)。

```sh
python3.12 -B -m unittest projects.doudizhu.test_game
python3.12 -B -m research.doudizhu.analysis
python3.12 -B -m benchmarks.doudizhu.arena --check
python3.12 -B -m benchmarks.doudizhu.train_bid --check
```

本机若只有 uv 管理的解释器，可用 `"$(uv python find 3.12 --offline)"` 替换命令中的 `python3.12`。

## 从发牌到结算

1. 54 张牌按点数比较，3 最小，依次至 A、2、小王、大王。每人 17 张，另留 3 张底牌。洗牌并随机确定先叫者，种子只交给裁判。
2. 按座位循环，每人叫一次。可不叫，或在 1、2、3 分中选严格高于现价的分数。叫 3 分立即定地主，否则第三人叫完后最高者当地主。三人均不叫，流局记零，底牌不公开。
3. 地主亮出三张底牌并加入手牌，持 20 张先出。首出不能过，跟牌时即使能压也可过。连续两家过牌，最后出牌者重获领出权。一次过牌不影响之后同轮再跟。
4. 任一人出完立即结束。地主单独一队，任一农民出完则两名农民同胜。每人净分之和恒为零。

| 牌型 | 本项目约定 |
| --- | --- |
| 单张、对子、三张 | 三张可以不带、带一张或带一对。带牌点数与主体不同。 |
| 顺子、连对 | 至少 5 张或 3 对，连续部分限定在 3 至 A。 |
| 飞机 | 至少两组连续三张。可不带，或每组带一张，或每组带一对。 |
| 四带两单、四带两对 | 四张同点加两张单牌或两个不同点数的对子，不按炸弹翻倍。 |
| 单翼与对翼 | 单翼可含对子，同点至多两张，可同时带大小王。对翼点数互异。翼牌不得与主体同点。可拆牌，含拆炸弹。 |
| 比大小 | 同型等长比较主体最高点，带牌不参与。四张同点单独打出为炸弹，压过任意普通牌。炸弹比点数，双王同出最大。 |

底分为地主叫分。每次炸弹或王炸都翻一倍，被盖住和末手也计。地主胜且农民全程未出牌为春天，农民胜且地主恰好出过一手为反春天，均再翻一倍。设底分乘总倍数为 b，地主胜时得 2b，两名农民各减 b，农民胜则反向。没有抢叫加倍、明牌、封顶、强制重发、癞子、比赛积分或地方牌型扩展。

## 接口与证据

[裁判](rules.py)使用不可变状态。内部用 `T`、`X`、`Y` 表示 10、小王、大王，网页收到单张中文字符串。策略仅接收即时行动者的 `View`，含自己的手牌、各家余牌数、公开记录、已公开底牌和合法动作。出牌顺序与打分均不依赖隐藏手牌或发牌种子。终局只返回结算和当前座位可见内容。

```python
from adapters import doudizhu as game

state = game.new_game(93000054)
while (seat := game.turn(state)) is not None:
    i = game.choose(state, "standard")
    print(seat, game.actions(state)[i]["label"])
    state = game.play(state, i)
print(game.result(state))
```

[数学推导](../../research/doudizhu/) · [策略、分数与边界](../../engines/doudizhu/) · [18 道分层练习](../../academy/doudizhu/) · [开发赛、冻结验收和 V3 训练](../../benchmarks/doudizhu/)

V2 在固定 Guard 对手的独立验收中超过 V1。新一批牌上的 V3 叫分实验未超过 V2。[V4.1 换边评测](../../benchmarks/doudizhu/followup_protocol.json)按同一副牌互换地主和农民两方，分别对比 V2 和 RLCard 规则策略。评测没有同算力限制，未检验真人水平。
